import asyncio
from datetime import timedelta

import pytest
from mistralai.workflows.testing import create_test_worker

from worker.cna.models import (
    WORKER_ACTIVITY_TIMEOUT_SECONDS,
    WORKER_SESSION_TIMEOUT_SECONDS,
)
from worker.workflows.orchestrator import (
    CnaOrchestratorWorkflow,
    create_task_branch,
    fetch_board,
    fetch_pr_status,
    mark_claimed,
    merge_pr,
    open_task_pr,
    publish_files,
    run_agent,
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
