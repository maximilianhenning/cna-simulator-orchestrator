import asyncio
import os
from datetime import timedelta

import mistralai.workflows as workflows
from mistralai.workflows import workflow

from worker.cna.board import demo_snapshot
from worker.cna.claiming import claim_tasks, retry_task
from worker.cna.models import (
    BoardSnapshot,
    DeferredTask,
    MergeOutcome,
    OrchestratorInput,
    OrchestratorOutput,
    PrView,
    Task,
    WorkerChanges,
    WorkerResult,
)
from worker.cna.policy import evaluate_merge
from worker.cna.prompts import branch_name, build_worker_prompt


@workflows.activity()
async def fetch_board(fixture: str | None) -> BoardSnapshot:
    if fixture == "demo":
        return demo_snapshot()
    if fixture is not None:
        raise ValueError(f"unknown fixture: {fixture}")
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    tasks = await client.list_open_tasks()
    closed = await client.list_closed_issue_numbers()
    ownership, doc = await client.fetch_ownership()
    return BoardSnapshot(
        tasks=tasks, closed_issue_numbers=closed, ownership=ownership, ownership_doc=doc
    )


@workflows.activity()
async def mark_claimed(task_numbers: list[int]) -> None:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    for number in task_numbers:
        await client.add_label(number, "status/in-flight")
        await client.comment_issue(
            number, "Claimed by cna-orchestrator. Worker session started."
        )


@workflows.activity(
    start_to_close_timeout=timedelta(minutes=90), retry_policy_max_attempts=1
)
async def run_agent(task: Task, prompt: str) -> WorkerChanges:
    from worker.cna.github import GitHubClient
    from worker.cna.runner import SandboxAgentRunner

    runner = SandboxAgentRunner(
        GitHubClient.from_env(), model=os.environ.get("CNA_WORKER_MODEL", "mistral-large-4")
    )
    return await runner.run(task, prompt)


@workflows.activity()
async def create_task_branch(task: Task) -> str:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    branch = branch_name(task)
    await client.create_branch(branch, await client.head_sha("main"))
    return branch


@workflows.activity()
async def publish_files(task: Task, branch: str, changes: WorkerChanges) -> None:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    for path, content in changes.files.items():
        await client.put_file(branch, path, content, f"task #{task.number}: update {path}")
    for path in changes.deleted:
        await client.delete_file(branch, path, f"task #{task.number}: delete {path}")


@workflows.activity()
async def open_task_pr(task: Task, branch: str, changes: WorkerChanges) -> WorkerResult:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    existing = await client.find_open_pr(branch)
    if existing is not None:
        return WorkerResult(
            task_number=task.number,
            branch=branch,
            pr_number=existing["number"],
            pr_url=existing["html_url"],
            summary=changes.summary,
        )
    pr = await client.create_pr(
        branch,
        f"Task #{task.number}: {task.title}",
        f"Closes #{task.number}\n\n{changes.summary}",
    )
    return WorkerResult(
        task_number=task.number,
        branch=branch,
        pr_number=pr["number"],
        pr_url=pr["html_url"],
        summary=changes.summary,
    )


@workflows.activity()
async def fetch_pr_status(pr_number: int) -> PrView:
    from worker.cna.github import GitHubClient

    return await GitHubClient.from_env().get_pr_view(pr_number)


@workflows.activity(retry_policy_max_attempts=1)
async def merge_pr(pr_number: int, expected_head_sha: str) -> MergeOutcome:
    from worker.cna.github import GitHubClient

    return await GitHubClient.from_env().merge_pr(pr_number, expected_head_sha)


@workflows.activity()
async def pre_merge_review(pr_number: int, task: Task) -> MergeOutcome:
    """Deterministic quality checks before merge. Catches what CI cannot."""
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    issues: list[str] = []

    pr = (await client._request("GET", f"/repos/{client.repo}/pulls/{pr_number}")).json()
    body = pr.get("body") or ""
    files = (
        await client._request(
            "GET", f"/repos/{client.repo}/pulls/{pr_number}/files", params={"per_page": 100}
        )
    ).json()

    # Check 1: PR body references the issue
    if f"#{task.number}" not in body and f"Closes #{task.number}" not in body:
        issues.append(f"PR body does not reference issue #{task.number}")

    # Check 2: data/chart files have source references
    for raw in files:
        path = raw["filename"]
        if path.startswith("src/scenario/") and path.endswith(".ts"):
            content = (await client._request(
                "GET", f"/repos/{client.repo}/contents/{path}",
                params={"ref": pr["head"]["ref"]},
            )).json()
            import base64
            text = base64.b64decode(content["content"]).decode()
            if "sourceId" not in text and "SourceReference" not in text and "source" not in text.lower():
                issues.append(f"{path} lacks source attribution")

    # Check 3: source file changes include test changes
    src_files = {f["filename"] for f in files if f["filename"].startswith("src/")}
    test_files = {f["filename"] for f in files if f["filename"].startswith("test/")}
    for src in src_files:
        base = src.replace("src/", "").replace(".ts", "")
        has_test = any(base.split("/")[-1] in t for t in test_files)
        if not has_test and not src.endswith("index.ts"):
            issues.append(f"{src} changed without matching test file")

    if issues:
        await client.comment_issue(
            task.number,
            f"Pre-merge review found issues on PR #{pr_number}:\n"
            + "\n".join(f"- {i}" for i in issues)
            + "\n\nPR left open for manual review.",
        )
        return MergeOutcome(
            pr_number=pr_number, merged=False,
            reason="pre-merge review: " + "; ".join(issues),
        )
    return MergeOutcome(pr_number=pr_number, merged=True, reason="pre-merge review passed")


@workflows.workflow.define(name="cna-orchestrator")
class CnaOrchestratorWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: OrchestratorInput) -> OrchestratorOutput:
        snapshot = await fetch_board(input.fixture)
        claimed, deferred = claim_tasks(
            snapshot.tasks, snapshot.closed_issue_numbers, input.max_workers
        )
        if input.retry_issue is not None:
            if input.max_workers != 1:
                raise ValueError("retry_issue requires max_workers=1")
            retry = retry_task(
                snapshot.tasks, snapshot.closed_issue_numbers, input.retry_issue
            )
            deferred.extend(
                DeferredTask(number=task.number, reason="not selected for retry")
                for task in claimed
                if task.number != retry.number
            )
            claimed = [retry]
            deferred = [
                entry for entry in deferred if entry.number != input.retry_issue
            ]
        output = OrchestratorOutput(
            claimed=[task.number for task in claimed], deferred=deferred
        )
        if input.dry_run or input.fixture is not None:
            output.notes.append(
                "dry run: no labels, sandboxes, branches, or merges were touched"
            )
            if input.fixture == "demo":
                output.notes.append("synthetic demo fixture; not real repository data")
            return output
        await mark_claimed([task.number for task in claimed])

        async def process(task: Task) -> tuple[WorkerResult, MergeOutcome]:
            prompt = build_worker_prompt(task, snapshot.ownership_doc)
            changes = await run_agent(task, prompt)
            branch = await create_task_branch(task)
            await publish_files(task, branch, changes)
            result = await open_task_pr(task, branch, changes)
            if result.pr_number is None:
                return result, MergeOutcome(
                    pr_number=0, merged=False, reason="no pull request"
                )
            deadline = workflow.now() + timedelta(minutes=input.max_wait_minutes)
            while True:
                view = await fetch_pr_status(result.pr_number)
                decision = evaluate_merge(view, task.track, snapshot.ownership)
                if decision.approved:
                    review = await pre_merge_review(result.pr_number, task)
                    if not review.merged:
                        return result, review
                    outcome = await merge_pr(result.pr_number, view.head_sha)
                    return result, outcome
                if decision.reason == "checks pending" and workflow.now() < deadline:
                    await workflow.sleep(timedelta(seconds=30))
                    continue
                return result, MergeOutcome(
                    pr_number=result.pr_number, merged=False, reason=decision.reason
                )

        async def process_safe(task: Task) -> tuple[WorkerResult, MergeOutcome]:
            """Wrapper that catches failures and unclaims the task for retry."""
            try:
                return await process(task)
            except Exception as error:
                from worker.cna.github import GitHubClient

                client = GitHubClient.from_env()
                reason = f"worker failed: {type(error).__name__}: {str(error)[:300]}"
                try:
                    await client._request(
                        "DELETE",
                        f"/repos/{client.repo}/issues/{task.number}/labels/status%2Fin-flight",
                    )
                    await client.comment_issue(
                        task.number,
                        f"Orchestrator run failed: {reason}\n\n"
                        "Issue returned to status/ready for retry on the next run.",
                    )
                except Exception:
                    pass
                return WorkerResult(
                    task_number=task.number,
                    branch="",
                    summary=reason,
                ), MergeOutcome(pr_number=0, merged=False, reason=reason)

        pairs = await asyncio.gather(*[process_safe(task) for task in claimed])
        output.results = [result for result, _ in pairs]
        output.merges = [outcome for _, outcome in pairs]
        return output
