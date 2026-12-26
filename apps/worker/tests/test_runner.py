from types import SimpleNamespace

import pytest
from mistralai import agents

import worker.cna.runner as runner_module
from worker.cna.models import Task
from worker.cna.runner import SandboxAgentRunner, _SeedHook


def test_seed_hook_round_trip_uses_json_constructor_arguments(tmp_path) -> None:
    output_path = tmp_path / "changes.json"
    hook = _SeedHook("dA==", str(output_path))

    restored = _SeedHook.from_unified_state(hook.serialize_unified()["state"])

    assert restored.tarball_b64 == "dA=="
    assert restored.output_path == str(output_path)


class FakeSeedSandbox:
    def __init__(self) -> None:
        self.uploads: list[tuple[str, bytes]] = []
        self.commands: list[str] = []

    async def write_file(self, name: str, content: bytes) -> str:
        self.uploads.append((name, content))
        return f"/hook/files/{name}"

    async def execute(self, command: str, timeout_seconds: int | None = None):
        self.commands.append(command)
        return SimpleNamespace(exit_code=0, stdout="", stderr="")


@pytest.mark.asyncio
async def test_seed_hook_uploads_payload_in_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_module, "_UPLOAD_CHUNK_BYTES", 4)
    sandbox = FakeSeedSandbox()
    hook = _SeedHook("YWJjZGVm", "/tmp/changes.json")

    await hook.on_create(SimpleNamespace(sandbox=sandbox))

    assert [name for name, _ in sandbox.uploads] == [
        "repo.tar.gz.b64.0000",
        "repo.tar.gz.b64.0001",
    ]
    assert b"".join(content for _, content in sandbox.uploads) == b"YWJjZGVm"
    assert sandbox.commands[0].startswith(
        "cat /hook/files/repo.tar.gz.b64.0000 "
        "/hook/files/repo.tar.gz.b64.0001 | base64 -d > repo.tar.gz && "
    )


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
    instances = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.environment = kwargs["environment"]
        FakeAgent.instances.append(self)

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
    FakeAgent.instances.clear()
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
    assert len(FakeAgent.instances) == 1
    completion = FakeAgent.instances[0].kwargs["completion"]
    assert completion.model_dump(include={"type", "model", "api_key_env_var"}) == {
        "type": "mistral",
        "model": "test-model",
        "api_key_env_var": "MISTRAL_CLIENT_API_KEY",
    }
