import asyncio
import os
import re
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
    WORKER_ACTIVITY_TIMEOUT_SECONDS,
)
from worker.cna.policy import check_file_safety, evaluate_merge
from worker.cna.prompts import branch_name, build_worker_prompt
from worker.cna.scope import scope_id_from_body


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
async def reconcile_labels() -> list[str]:
    """Fix orphaned or contradictory labels left by prior runs.

    - Closed issues with status/in-flight: remove the label.
    - Open issues with both status/ready and status/in-flight: keep in-flight
      only if an open PR references the issue, otherwise restore ready.
    - Open issues with status/in-flight but no open PR: restore ready.
    """
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    notes: list[str] = []
    in_flight = await client.list_issues_with_label("status/in-flight")
    open_prs = await client.list_open_prs()
    pr_issue_numbers: set[int] = set()
    for pr in open_prs:
        pr_body = ""
        try:
            raw = await client.get_pr(pr["number"])
            pr_body = raw.get("body") or ""
        except Exception:
            pass
        import re

        for match in re.findall(r"\b(?:[Cc]loses|[Rr]efs)\s+#(\d+)", pr_body):
            pr_issue_numbers.add(int(match))

    for issue in in_flight:
        number = issue["number"]
        labels = issue["labels"]
        if issue["is_pr"]:
            continue
        if issue["state"] == "closed":
            await client.remove_label(number, "status/in-flight")
            notes.append(f"#{number}: removed status/in-flight from closed issue")
            continue
        has_ready = "status/ready" in labels
        has_open_pr = number in pr_issue_numbers
        if has_open_pr:
            if has_ready:
                await client.remove_label(number, "status/ready")
                notes.append(f"#{number}: removed contradictory status/ready (PR open)")
        else:
            await client.remove_label(number, "status/in-flight")
            if not has_ready:
                await client.add_label(number, "status/ready")
            notes.append(f"#{number}: orphaned in-flight, restored status/ready")
    return notes


MAX_TASK_ATTEMPTS = 3

# Comments that reset the attempt counter. Each reset grants a fresh set of
# MAX_TASK_ATTEMPTS attempts. Without reset handling, the cumulative claim
# count re-escalates an issue immediately after its needs-human label is
# cleared — making every clear futile. Deliberately NOT included:
# "returned to status/ready" (release_task) — that is part of the normal
# retry cycle the limit exists to bound.
RESET_MARKERS = (
    "Task has been attempted",   # escalation — grants a fresh round after clear
    "Janitor: Cleared",          # janitor reset
    "Scope reduced",             # manual scope-reduction reset
    "Clearing needs-human",      # manual clear
    "Root causes resolved",      # manual clear
)


@workflows.activity()
async def check_retry_limits(task_numbers: list[int]) -> list[int]:
    """Check which tasks have exceeded the max attempt count.

    Returns task numbers that should be escalated to needs-human instead of claimed.
    Counts 'Claimed by cna-orchestrator' comments since the most recent reset
    marker (escalation, janitor clear, or manual reset). Each reset grants a
    fresh set of MAX_TASK_ATTEMPTS attempts.
    """
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    exhausted: list[int] = []
    for number in task_numbers:
        comments = await client.get_issue_comments(number)
        last_reset = -1
        for i, c in enumerate(comments):
            if any(marker in c["body"] for marker in RESET_MARKERS):
                last_reset = i
        claim_count = sum(
            1 for c in comments[last_reset + 1:]
            if "Claimed by cna-orchestrator" in c["body"]
        )
        if claim_count >= MAX_TASK_ATTEMPTS:
            exhausted.append(number)
            await client.add_label(number, "needs-human")
            await client.comment_issue(
                number,
                f"Task has been attempted {claim_count} times without success. "
                f"Added needs-human label — manual intervention required.",
            )
    return exhausted


@workflows.activity()
async def cleanup_stale_branches() -> list[str]:
    """Delete cna/* and vibe/* branches whose PRs are merged or closed.

    Safety: only deletes branches with NO unique commits (fully merged into
    main). Branches with unmerged work are skipped, even if they have no
    open PR — this prevents destroying checkpoint-resume state or work from
    crashed worker sessions that haven't created a PR yet.
    """
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    notes: list[str] = []
    open_prs = await client.list_open_prs()
    open_branch_names = {pr["head"] for pr in open_prs}

    for prefix in ("cna/", "vibe/"):
        branches = await client.list_branches(prefix=prefix)
        for branch in branches:
            if branch in open_branch_names:
                continue
            try:
                if await client.branch_has_unique_commits(branch):
                    notes.append(f"Skipped {branch}: has unmerged commits")
                    continue
                await client.delete_branch(branch)
                notes.append(f"Deleted stale branch: {branch}")
            except Exception as e:
                notes.append(f"Failed to delete {branch}: {e}")
    return notes


@workflows.activity()
async def mark_claimed(task_numbers: list[int]) -> None:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    for number in task_numbers:
        issue = await client.get_issue(number)
        current_labels = [l["name"] for l in issue.get("labels", [])]
        new_labels = [
            l for l in current_labels if l != "status/ready"
        ]
        if "status/in-flight" not in new_labels:
            new_labels.append("status/in-flight")
        await client.replace_labels(number, new_labels)
        await client.comment_issue(
            number, "Claimed by cna-orchestrator. Worker session started."
        )


@workflows.activity()
async def release_task(task_number: int, reason: str) -> None:
    """Return a task to status/ready after a retryable failure."""
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    labels_updated = False
    try:
        issue = await client.get_issue(task_number)
        current_labels = [l["name"] for l in issue.get("labels", [])]
        new_labels = [
            l for l in current_labels if l != "status/in-flight"
        ]
        if "status/ready" not in new_labels:
            new_labels.append("status/ready")
        await client.replace_labels(task_number, new_labels)
        labels_updated = True
    except Exception:
        pass
    status_note = (
        "Returned to status/ready for retry."
        if labels_updated
        else "WARNING: Failed to update labels — issue may still be status/in-flight. Manual label fix needed."
    )
    await client.comment_issue(
        task_number,
        f"Released by orchestrator: {reason}\n\n{status_note}",
    )


@workflows.activity(retry_policy_max_attempts=1)
async def complete_task(task_number: int) -> None:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    issue = await client.get_issue(task_number)
    body = issue.get("body") or ""
    if scope_id_from_body(body) is None:
        try:
            await client.remove_label(task_number, "status/in-flight")
        except Exception:
            pass
        return
    await client.ensure_label("status/review")
    for label in ("status/in-flight", "status/ready"):
        try:
            await client.remove_label(task_number, label)
        except Exception:
            pass
    await client.add_label(task_number, "status/review")
    await client.comment_issue(
        task_number,
        "Pull request merged. This scope-linked issue is intentionally still open "
        "in status/review. cna-issuer will close it only after the structured "
        "baseline contains completion evidence, explicit retirement, or proven "
        "replacement; otherwise a human must release it for further work.",
    )


@workflows.activity()
async def escalate_task(task_number: int, reason: str) -> None:
    """Mark a task as needing human attention. Keeps in-flight, adds needs-human."""
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    try:
        await client.add_label(task_number, "needs-human")
    except Exception:
        pass
    await client.comment_issue(
        task_number,
        f"Escalated by orchestrator: {reason}\n\nAdded needs-human label.",
    )


@workflows.activity(
    start_to_close_timeout=timedelta(seconds=WORKER_ACTIVITY_TIMEOUT_SECONDS),
    retry_policy_max_attempts=1,
)
async def run_agent(task: Task, prompt: str, resume_ref: str | None = None) -> WorkerChanges:
    from worker.cna.github import GitHubClient
    from worker.cna.runner import SandboxAgentRunner

    runner = SandboxAgentRunner(
        GitHubClient.from_env(), model=os.environ.get("CNA_WORKER_MODEL", "mistral-large-4")
    )
    return await runner.run(task, prompt, resume_ref=resume_ref)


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


def task_pr_body(task: Task, summary: str) -> str:
    keyword = "Refs" if scope_id_from_body(task.body) is not None else "Closes"
    return f"{keyword} #{task.number}\n\n{summary}"


@workflows.activity(retry_policy_max_attempts=1)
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
        task_pr_body(task, changes.summary),
    )
    return WorkerResult(
        task_number=task.number,
        branch=branch,
        pr_number=pr["number"],
        pr_url=pr["html_url"],
        summary=changes.summary,
    )


SHARED_CONFLICT_FILES = {
    "docs/rules-coverage.md",
    "docs/source-issues.md",
    "docs/automation/progress-log.md",
    "docs/scope-baseline.json",
    "docs/scope-baseline.md",
    "docs/scope-overrides.json",
    "docs/scope-legacy-issues.json",
}


@workflows.activity()
async def check_shared_file_conflicts(files: list[str]) -> list[str]:
    """Check if any open PR modifies the same shared files. Returns warnings."""
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    overlapping = SHARED_CONFLICT_FILES & set(files)
    if not overlapping:
        return []

    open_prs = await client.list_open_prs()
    warnings: list[str] = []
    for pr in open_prs:
        try:
            pr_files = await client.get_pr_files(pr["number"])
            pr_file_names = {f["filename"] for f in pr_files}
            conflict_files = overlapping & pr_file_names
            if conflict_files:
                warnings.append(
                    f"PR #{pr['number']} also modifies: {sorted(conflict_files)}"
                )
        except Exception:
            pass
    return warnings


@workflows.activity()
async def check_resume(task: Task) -> dict | None:
    """Check for an existing open PR for this task. Returns previous work context or None."""
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    existing = await client.find_open_pr_for_issue(task.number)
    if existing is None:
        return None
    return await client.fetch_pr_changes(existing["number"])


@workflows.activity()
async def fetch_pr_status(pr_number: int) -> PrView:
    from worker.cna.github import GitHubClient

    return await GitHubClient.from_env().get_pr_view(pr_number)


@workflows.activity(retry_policy_max_attempts=1)
async def merge_pr(pr_number: int, expected_head_sha: str) -> MergeOutcome:
    from worker.cna.github import GitHubClient

    return await GitHubClient.from_env().merge_pr(pr_number, expected_head_sha)


@workflows.activity()
async def close_pr_with_comment(pr_number: int, comment: str) -> None:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    await client.close_pr(pr_number, comment)


@workflows.activity()
async def comment_on_issue(issue_number: int, comment: str) -> None:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    await client.comment_issue(issue_number, comment)


def _has_matching_test(src: str, test_files: set[str]) -> bool:
    """Check if a source file has a corresponding test file.

    Uses precise filename matching — not substring matching — to avoid false
    positives where short names (e.g., 'cp.ts') match unrelated test files
    (e.g., 'cp-economy.test.ts').
    """
    src_base = src.replace("src/", "").replace(".ts", "")
    src_name = src_base.split("/")[-1]

    # Sharded files: map-terrain/section-*.ts → map-terrain/section-*.test.ts
    if "/map-terrain/section-" in src:
        section = src.split("/section-")[-1].replace(".ts", "")
        expected = f"section-{section}"
        return any(
            t.replace("test/", "").replace(".test.ts", "").split("/")[-1] == expected
            for t in test_files
        )

    for t in test_files:
        test_base = t.replace("test/", "").replace(".test.ts", "").replace(".ts", "")
        test_name = test_base.split("/")[-1]

        # Exact filename match
        if src_name == test_name:
            return True

        # Word-overlap for reversed-word names
        # e.g., italian-characteristics.ts → unit-characteristics-italian.test.ts
        # Require >=2 source words to prevent single-word false positives
        # (e.g., 'cp.ts' must NOT match 'cp-economy.test.ts').
        src_words = set(src_name.replace("-", " ").replace("_", " ").split())
        test_words = set(test_name.replace("-", " ").replace("_", " ").split())
        src_words.discard("test")
        test_words.discard("test")
        if len(src_words) >= 2 and src_words.issubset(test_words):
            return True

    return False


@workflows.activity()
async def pre_merge_review(pr_number: int, task: Task) -> MergeOutcome:
    """Deterministic quality checks before merge. Catches what CI cannot."""
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    issues: list[str] = []

    pr = await client.get_pr(pr_number)
    body = pr.get("body") or ""
    files = await client.get_pr_files(pr_number)

    # Check 0: file safety — no binary artifacts, forbidden dirs, or page images
    issues.extend(check_file_safety(files))

    # Check 1: PR body references the issue without closing scope-managed work
    if scope_id_from_body(task.body) is not None:
        if not re.search(rf"\bRefs\s+#{task.number}\b", body, re.IGNORECASE):
            issues.append(f"scope-linked PR body must contain Refs #{task.number}")
        if re.search(rf"\bCloses\s+#{task.number}\b", body, re.IGNORECASE):
            issues.append(f"scope-linked PR body must not contain Closes #{task.number}")
    elif f"#{task.number}" not in body:
        issues.append(f"PR body does not reference issue #{task.number}")

    # Check 2: scan text files for secrets; data/chart files need source refs
    SECRET_PATTERN = re.compile(
        r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
        r"|(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password)\s*[:=]\s*[\"'][^\"'\n]{8,}[\"']",
        re.IGNORECASE,
    )
    for raw in files:
        path = raw["filename"]
        # Scan all TypeScript and script files for secrets, not just src/
        is_scannable = (
            path.endswith(".ts")
            or path.endswith(".mjs")
            or path.endswith(".py")
            or path.endswith(".json")
        ) and not path.endswith(".d.ts")
        if is_scannable:
            text = await client.get_file_content(path, pr["head"]["ref"])
            if SECRET_PATTERN.search(text):
                issues.append(f"{path} contains a possible secret or private key")
            if path.startswith("src/scenario/") and path.endswith(".ts"):
                if "sourceId" not in text and "SourceReference" not in text and "source" not in text.lower():
                    issues.append(f"{path} lacks source attribution")

    # Check 3: source file changes include test changes.
    # Integration files (module.ts, state.ts, types.ts, index.ts, zoc.ts) are exempt
    # from the 1:1 mapping — they wire things together and are tested indirectly
    # through the leaf modules they compose. Requiring their test files to change
    # on every PR creates noise without catching real gaps.
    INTEGRATION_FILES = {"module.ts", "state.ts", "types.ts", "index.ts", "zoc.ts"}
    src_files = {f["filename"] for f in files if f["filename"].startswith("src/")}
    test_files = {f["filename"] for f in files if f["filename"].startswith("test/")}
    leaf_src_files = {
        src for src in src_files
        if src.split("/")[-1] not in INTEGRATION_FILES
    }
    # Overall: if any source changed, at least one test must change.
    if src_files and not test_files:
        issues.append("source files changed but no test files were updated")
    # Per-leaf-module: each leaf source file needs its corresponding test file.
    for src in leaf_src_files:
        if not _has_matching_test(src, test_files):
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


RETRYABLE_REASONS = {
    "checks failing or absent",
    "merge conflict",
    "pr state is closed",
}
ESCALATION_REASONS = {
    "human review required",
}


def _classify_failure(reason: str) -> str:
    """Classify a merge failure reason into an action category."""
    if reason.startswith("pre-merge review:"):
        return "escalate"
    if reason.startswith("files outside track ownership:"):
        return "release"
    if reason.startswith("merge refused:"):
        return "release"
    if reason in RETRYABLE_REASONS:
        return "release"
    if reason in ESCALATION_REASONS:
        return "escalate"
    if reason == "checks pending":
        return "release"
    return "release"


@workflows.workflow.define(name="cna-orchestrator")
class CnaOrchestratorWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: OrchestratorInput) -> OrchestratorOutput:
        workflow_deadline = workflow.now() + timedelta(hours=3)

        if not input.dry_run and input.fixture is None:
            reconcile_notes = await reconcile_labels()
            branch_notes = await cleanup_stale_branches()
            reconcile_notes.extend(branch_notes)
        else:
            reconcile_notes = []

        snapshot = await fetch_board(input.fixture)
        claimed, deferred = claim_tasks(
            snapshot.tasks, snapshot.closed_issue_numbers, input.max_workers
        )

        if not input.dry_run and input.fixture is None and claimed:
            exhausted = await check_retry_limits([t.number for t in claimed])
            if exhausted:
                claimed = [t for t in claimed if t.number not in exhausted]
                deferred.extend(
                    DeferredTask(number=n, reason="max attempts exceeded, needs-human")
                    for n in exhausted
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
        output.notes.extend(reconcile_notes)
        if input.dry_run or input.fixture is not None:
            output.notes.append(
                "dry run: no labels, sandboxes, branches, or merges were touched"
            )
            if input.fixture == "demo":
                output.notes.append("synthetic demo fixture; not real repository data")
            return output
        await mark_claimed([task.number for task in claimed])

        async def process(task: Task) -> tuple[WorkerResult, MergeOutcome]:
            # Check for previous work from a prior attempt (checkpoint-resume).
            # If found, seed the worker from the PR branch so previous changes
            # are already applied, and include resume context in the prompt.
            previous_work = await check_resume(task)
            resume_ref = previous_work["branch"] if previous_work else None

            prompt = build_worker_prompt(task, snapshot.ownership_doc, previous_work)
            changes = await run_agent(task, prompt, resume_ref=resume_ref)
            branch = await create_task_branch(task)
            await publish_files(task, branch, changes)
            result = await open_task_pr(task, branch, changes)
            if result.pr_number is None:
                await release_task(task.number, "no pull request created")
                return result, MergeOutcome(
                    pr_number=0, merged=False, reason="no pull request"
                )
            # Check for shared-file conflicts with other open PRs
            pr_files_response = await fetch_pr_status(result.pr_number)
            conflict_warnings = await check_shared_file_conflicts(pr_files_response.files)
            if conflict_warnings:
                await comment_on_issue(
                    task.number,
                    f"⚠️ Shared-file conflict risk on PR #{result.pr_number}:\n"
                    + "\n".join(f"- {w}" for w in conflict_warnings)
                    + "\n\nMerge may conflict. Consider rebasing before merge.",
                )

            # Run pre-merge review immediately — it checks PR body, file ownership,
            # and test coverage, none of which depend on CI results. This runs
            # while CI is still executing, parallelizing what was previously sequential.
            review = await pre_merge_review(result.pr_number, task)
            if not review.merged:
                await escalate_task(task.number, review.reason)
                return result, review

            deadline = workflow.now() + timedelta(minutes=input.max_wait_minutes)
            while True:
                if workflow.now() > workflow_deadline:
                    await release_task(task.number, "workflow deadline exceeded")
                    return result, MergeOutcome(
                        pr_number=result.pr_number,
                        merged=False,
                        reason="workflow deadline exceeded",
                    )
                view = await fetch_pr_status(result.pr_number)
                decision = evaluate_merge(view, task.track, snapshot.ownership)
                if decision.approved:
                    # Pre-merge review already passed — merge directly.
                    outcome = await merge_pr(result.pr_number, view.head_sha)
                    if outcome.merged:
                        await complete_task(task.number)
                    else:
                        action = _classify_failure(outcome.reason)
                        if action == "escalate":
                            await escalate_task(task.number, outcome.reason)
                        else:
                            await release_task(task.number, outcome.reason)
                    return result, outcome
                if decision.reason == "merge conflict":
                    await close_pr_with_comment(
                        result.pr_number,
                        f"Closing: PR has merge conflicts with main. "
                        f"Issue #{task.number} returned to status/ready for a fresh attempt.",
                    )
                    await release_task(task.number, "merge conflict — PR closed")
                    return result, MergeOutcome(
                        pr_number=result.pr_number,
                        merged=False,
                        reason="merge conflict — PR closed, issue released",
                    )
                if decision.reason == "checks pending" and workflow.now() < deadline:
                    await workflow.sleep(timedelta(seconds=30))
                    continue
                action = _classify_failure(decision.reason)
                if action == "escalate":
                    await escalate_task(task.number, decision.reason)
                else:
                    await release_task(task.number, decision.reason)
                return result, MergeOutcome(
                    pr_number=result.pr_number, merged=False, reason=decision.reason
                )

        async def process_safe(task: Task) -> tuple[WorkerResult, MergeOutcome]:
            """Wrapper that catches failures and releases the task for retry.

            Distinguishes transient errors (auto-retry) from persistent errors
            (escalate with context).
            """
            try:
                return await process(task)
            except Exception as error:
                error_str = str(error)
                reason = f"worker failed: {type(error).__name__}: {error_str[:300]}"

                # Classify error: transient vs persistent
                is_transient = any(
                    pattern in error_str.lower()
                    for pattern in [
                        "timed out",
                        "timeout",
                        "rate limit",
                        "connection",
                        "network",
                        "temporarily unavailable",
                        "502",
                        "503",
                        "504",
                    ]
                )
                is_persistent = any(
                    pattern in error_str
                    for pattern in [
                        "RestrictedWorkflowAccessError",
                        "ValidationError",
                        "authentication",
                        "permission denied",
                        "not found",
                    ]
                )

                try:
                    if is_transient and not is_persistent:
                        # Transient error — release for auto-retry on next run
                        await release_task(task.number, f"transient error, auto-retry: {reason[:200]}")
                    elif is_persistent:
                        # Persistent error — escalate with context
                        await escalate_task(task.number, f"persistent error: {reason[:300]}")
                    else:
                        # Unknown error — release for retry (default)
                        await release_task(task.number, reason)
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
