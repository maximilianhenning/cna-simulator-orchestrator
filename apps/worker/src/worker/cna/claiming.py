from .board import is_claimable
from .models import DeferredTask, Task

PRIORITY_ORDER = {"high": 0, "normal": 1, "low": 2}


def claim_tasks(
    tasks: list[Task], closed_issue_numbers: set[int], max_workers: int
) -> tuple[list[Task], list[DeferredTask]]:
    claimed: list[Task] = []
    deferred: list[DeferredTask] = []
    for task in tasks:
        if not is_claimable(task):
            deferred.append(
                DeferredTask(
                    number=task.number,
                    reason="not ready, in flight, blocked, or needs human",
                )
            )
            continue
        open_dependencies = [
            number for number in task.dependencies if number not in closed_issue_numbers
        ]
        if open_dependencies:
            deferred.append(
                DeferredTask(
                    number=task.number,
                    reason=f"open dependencies: {open_dependencies}",
                )
            )
            continue
        claimed.append(task)
    claimed.sort(key=lambda task: (PRIORITY_ORDER.get(task.priority, 1), task.number))
    selected = claimed[:max_workers]
    deferred.extend(
        DeferredTask(number=task.number, reason="over concurrency cap")
        for task in claimed[max_workers:]
    )
    return selected, deferred


def retry_task(tasks: list[Task], closed_issue_numbers: set[int], number: int) -> Task:
    task = next((candidate for candidate in tasks if candidate.number == number), None)
    if task is None:
        raise ValueError(f"issue #{number} is not on the board")
    if "status/in-flight" not in task.labels:
        raise ValueError(f"issue #{number} is not in flight")
    tracks = [label for label in task.labels if label.startswith("track/")]
    if len(tracks) != 1:
        raise ValueError(f"issue #{number} must have exactly one track")
    if {"status/blocked", "needs-human"}.intersection(task.labels):
        raise ValueError(f"issue #{number} is blocked or needs human")
    open_dependencies = [
        dependency
        for dependency in task.dependencies
        if dependency not in closed_issue_numbers
    ]
    if open_dependencies:
        raise ValueError(f"issue #{number} has open dependencies: {open_dependencies}")
    return task
