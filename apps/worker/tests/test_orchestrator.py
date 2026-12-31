import asyncio
from datetime import timedelta

import pytest
from mistralai.workflows.testing import create_test_worker

from worker.cna.github import GitHubClient
from worker.cna.models import (
    WORKER_ACTIVITY_TIMEOUT_SECONDS,
    WORKER_SESSION_TIMEOUT_SECONDS,
    Task,
)
from worker.workflows.orchestrator import (
    CnaOrchestratorWorkflow,
    complete_task,
    create_task_branch,
    fetch_board,
    fetch_pr_status,
    mark_claimed,
    merge_pr,
    open_task_pr,
    publish_files,
    pre_merge_review,
    run_agent,
    task_pr_body,
)

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=10)

ACTIVITIES = [
    fetch_board,
    mark_claimed,
    run_agent,
    create_task_branch,
    publish_files,
    open_task_pr,
    fetch_pr_status,
    merge_pr,
]


def test_run_agent_activity_has_explicit_worker_timeout() -> None:
    assert run_agent.__wf_activity_params__["start_to_close_timeout_seconds"] == timedelta(
        seconds=WORKER_ACTIVITY_TIMEOUT_SECONDS
    ).total_seconds()
    assert WORKER_ACTIVITY_TIMEOUT_SECONDS - WORKER_SESSION_TIMEOUT_SECONDS >= 10 * 60


@pytest.mark.asyncio
async def test_demo_fixture_claims_only_ready_task(temporal_env) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[CnaOrchestratorWorkflow],
        activities=ACTIVITIES,
    ):
        handle = await temporal_env.client.start_workflow(
            "cna-orchestrator",
            {"fixture": "demo", "dry_run": True},
            id="test-cna-orchestrator-demo",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)

    assert result["claimed"] == [901]
    assert {entry["number"] for entry in result["deferred"]} == {902, 903}
    assert result["results"] == []
    assert result["merges"] == []
    assert any("dry run" in note for note in result["notes"])
    assert any("synthetic" in note for note in result["notes"])


@pytest.mark.asyncio
async def test_empty_board_claims_nothing(temporal_env) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[CnaOrchestratorWorkflow],
        activities=ACTIVITIES,
    ):
        handle = await temporal_env.client.start_workflow(
            "cna-orchestrator",
            {"fixture": "demo", "dry_run": True, "max_workers": 0},
            id="test-cna-orchestrator-empty",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)

    assert result["claimed"] == []
    assert result["results"] == []


@pytest.mark.asyncio
async def test_retry_issue_selects_only_the_named_in_flight_task(temporal_env) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[CnaOrchestratorWorkflow],
        activities=ACTIVITIES,
    ):
        handle = await temporal_env.client.start_workflow(
            "cna-orchestrator",
            {
                "fixture": "demo",
                "dry_run": True,
                "max_workers": 1,
                "retry_issue": 903,
            },
            id="test-cna-orchestrator-retry",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)

    assert result["claimed"] == [903]
    assert {entry["number"] for entry in result["deferred"]} == {901, 902}
    assert result["results"] == []
    assert result["merges"] == []


def make_task(body: str) -> Task:
    return Task(number=7, title="Task", body=body, track="mechanics")


def test_scope_pr_uses_refs_while_legacy_pr_uses_closes() -> None:
    scope = make_task("<!-- cna-scope-id: RULE-01-TEST -->")
    legacy = make_task("Legacy body")
    assert task_pr_body(scope, "summary").startswith("Refs #7\n\nsummary")
    assert task_pr_body(legacy, "summary").startswith("Closes #7\n\nsummary")


class CompletionClient:
    def __init__(self, body: str):
        self.body = body
        self.removed = []
        self.added = []
        self.comments = []
        self.ensure = []

    async def get_issue(self, number):
        return {"number": number, "body": self.body, "state": "open"}

    async def ensure_label(self, label):
        self.ensure.append(label)

    async def remove_label(self, number, label):
        self.removed.append(label)

    async def add_label(self, number, label):
        self.added.append(label)

    async def comment_issue(self, number, body):
        self.comments.append(body)


@pytest.mark.asyncio
async def test_complete_scope_task_moves_to_review_without_closing(monkeypatch) -> None:
    client = CompletionClient("<!-- cna-scope-id: RULE-01-TEST -->")
    monkeypatch.setattr(GitHubClient, "from_env", classmethod(lambda cls: client))
    await complete_task(7)
    assert client.removed == ["status/in-flight", "status/ready"]
    assert client.added == ["status/review"]
    assert client.ensure == ["status/review"]
    assert "intentionally still open" in client.comments[0]


@pytest.mark.asyncio
async def test_complete_legacy_task_keeps_legacy_cleanup(monkeypatch) -> None:
    client = CompletionClient("Legacy body")
    monkeypatch.setattr(GitHubClient, "from_env", classmethod(lambda cls: client))
    await complete_task(7)
    assert client.removed == ["status/in-flight"]
    assert client.added == []
    assert client.comments == []


class ReviewClient:
    def __init__(self, body: str):
        self.body = body
        self.comments = []

    async def get_pr(self, number):
        return {"body": self.body, "head": {"ref": "cna/7-task"}}

    async def get_pr_files(self, number):
        return []

    async def comment_issue(self, number, body):
        self.comments.append(body)


@pytest.mark.asyncio
async def test_pre_merge_review_rejects_scope_auto_close(monkeypatch) -> None:
    client = ReviewClient("Closes #7\n\nsummary")
    monkeypatch.setattr(GitHubClient, "from_env", classmethod(lambda cls: client))
    task = make_task("<!-- cna-scope-id: RULE-01-TEST -->")
    outcome = await pre_merge_review(70, task)
    assert not outcome.merged
    assert "must contain Refs #7" in outcome.reason
    assert "must not contain Closes #7" in outcome.reason


@pytest.mark.asyncio
async def test_pre_merge_review_accepts_scope_refs(monkeypatch) -> None:
    client = ReviewClient("Refs #7\n\nsummary")
    monkeypatch.setattr(GitHubClient, "from_env", classmethod(lambda cls: client))
    task = make_task("<!-- cna-scope-id: RULE-01-TEST -->")
    outcome = await pre_merge_review(70, task)
    assert outcome.merged
