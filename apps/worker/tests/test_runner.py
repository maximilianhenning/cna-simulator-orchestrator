from types import SimpleNamespace

import pytest
from mistralai import agents

from worker.cna.models import Task
from worker.cna.runner import SandboxAgentRunner, _SeedHook


def test_seed_hook_round_trip_uses_json_constructor_arguments(tmp_path) -> None:
    output_path = tmp_path / "changes.json"
    hook = _SeedHook("dA==", str(output_path))

    restored = _SeedHook.from_unified_state(hook.serialize_unified()["state"])

    assert restored.tarball_b64 == "dA=="
    assert restored.output_path == str(output_path)


class FakeSandbox:
    async def execute(self, command: str, timeout_seconds: int | None = None):
        assert command == "cd repo && git status --porcelain"
        return SimpleNamespace(
            exit_code=0,
            stdout=" M changed.txt\nD  deleted.txt\n?? new.txt\n",
            stderr="",
        )

    async def read_file(self, path: str) -> bytes:
        return {
            "repo/changed.txt": b"changed content",
            "repo/new.txt": b"new content",
        }[path]


class FakeAgent:
    def __init__(self, **kwargs) -> None:
        self.environment = kwargs["environment"]

    async def run(self, prompt: str):
        assert "Work on task #7: Example task" in prompt
        hook = self.environment.hooks[0]
        restored = _SeedHook.from_unified_state(hook.serialize_unified()["state"])
        await restored.on_destroy(SimpleNamespace(sandbox=FakeSandbox()))
        return agents.Completed(
            session_id="session",
            turn_id="turn",
            cursor="cursor",
            text="done",
            output=None,
        )


class FakeGitHub:
    async def fetch_tarball(self, ref: str) -> bytes:
        assert ref == "main"
        return b"tarball"


@pytest.mark.asyncio
async def test_runner_collects_changes_from_rebuilt_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agents, "Agent", FakeAgent)
    runner = SandboxAgentRunner(FakeGitHub(), model="test-model")

    changes = await runner.run(
        Task(number=7, title="Example task", track="data"),
        "test prompt",
    )

    assert changes.files == {
        "changed.txt": "changed content",
        "new.txt": "new content",
    }
    assert changes.deleted == ["deleted.txt"]
