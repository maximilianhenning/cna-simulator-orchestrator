import pytest

from worker.cna.claiming import claim_tasks, retry_task
from worker.cna.models import Task


def make_task(number: int, **overrides) -> Task:
    params = {
        "number": number,
        "title": f"task {number}",
        "track": "data",
        "labels": ["track/data", "status/ready"],
    }
    params.update(overrides)
    return Task(**params)


def test_ready_task_is_claimed() -> None:
    claimed, deferred = claim_tasks([make_task(1)], set(), 2)
    assert [task.number for task in claimed] == [1]
    assert deferred == []


def test_open_dependency_defers_task() -> None:
    claimed, deferred = claim_tasks([make_task(2, dependencies=[1])], set(), 2)
    assert claimed == []
    assert deferred[0].number == 2
    assert "open dependencies" in deferred[0].reason


def test_closed_dependency_allows_claim() -> None:
    claimed, _ = claim_tasks([make_task(2, dependencies=[1])], {1}, 2)
    assert [task.number for task in claimed] == [2]


def test_in_flight_task_is_deferred() -> None:
    task = make_task(3, labels=["track/data", "status/ready", "status/in-flight"])
    claimed, deferred = claim_tasks([task], set(), 2)
    assert claimed == []
    assert deferred[0].number == 3


def test_priority_order_and_cap() -> None:
    tasks = [
        make_task(1, priority="low", labels=["track/data", "status/ready", "priority/low"]),
        make_task(2, priority="high", labels=["track/data", "status/ready", "priority/high"]),
        make_task(3),
    ]
    claimed, deferred = claim_tasks(tasks, set(), 2)
    assert [task.number for task in claimed] == [2, 3]
    assert [(d.number, d.reason) for d in deferred] == [(1, "over concurrency cap")]


def test_retry_allows_an_in_flight_task() -> None:
    task = make_task(3, labels=["track/data", "status/in-flight"])
    assert retry_task([task], set(), 3) == task


def test_retry_rejects_a_task_that_is_not_in_flight() -> None:
    with pytest.raises(ValueError, match="not in flight"):
        retry_task([make_task(1)], set(), 1)


def test_retry_preserves_track_blocker_and_dependency_checks() -> None:
    blocked = make_task(
        2,
        labels=["track/data", "status/in-flight", "status/blocked"],
    )
    with pytest.raises(ValueError, match="blocked or needs human"):
        retry_task([blocked], set(), 2)

    dependency = make_task(
        3,
        labels=["track/data", "status/in-flight"],
        dependencies=[1],
    )
    with pytest.raises(ValueError, match="open dependencies"):
        retry_task([dependency], set(), 3)
    assert retry_task([dependency], {1}, 3) == dependency

    untracked = make_task(4, labels=["status/in-flight"])
    with pytest.raises(ValueError, match="exactly one track"):
        retry_task([untracked], set(), 4)
