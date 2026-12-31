import pytest

from worker.cna.models import Task
from worker.cna.prompts import branch_name, build_worker_prompt


def make_task() -> Task:
    return Task(
        number=17,
        title="Transcribe the barrage CRT!",
        body="Source: S1 PDF 97.",
        track="data",
        labels=["track/data", "status/ready"],
    )


def test_prompt_contains_task_and_binding_rules() -> None:
    prompt = build_worker_prompt(make_task(), "OWNERSHIP DOC")
    assert "#17 Transcribe the barrage CRT!" in prompt
    assert "Source: S1 PDF 97." in prompt
    assert "Never invent rules" in prompt
    assert "Never read a PDF directly" in prompt
    assert "150 DPI or lower" in prompt
    assert "needs-human" in prompt
    assert "Never git add -A" in prompt
    assert "OWNERSHIP DOC" in prompt
    assert "Do not push anywhere" in prompt
    assert "count" in prompt.lower() and "test" in prompt.lower()


def test_mechanics_prompt_requires_exact_test_names_and_bounded_sessions() -> None:
    task = Task(number=18, title="Implement a mechanic", track="mechanics")
    prompt = build_worker_prompt(task, "OWNERSHIP DOC")
    assert "exact same basename" in prompt
    assert "110 minutes" in prompt
    assert "120 minutes" not in prompt


def test_branch_name_is_slugified() -> None:
    assert branch_name(make_task()) == "cna/17-transcribe-the-barrage-crt"


def test_branch_name_handles_empty_slug() -> None:
    task = Task(number=5, title="!!!", track="data")
    assert branch_name(task) == "cna/5-task"
