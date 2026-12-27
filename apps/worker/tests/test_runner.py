from types import SimpleNamespace

import pytest
from mistralai import agents
from mistralai.vibe_agents.sdk.client.protocol_errors import ProtocolError

import worker.cna.runner as runner_module
from worker.cna.memory import WorkerMemoryGuardrail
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
    assert (
        "printf '%s\\n' '.cache/' 'dist/' 'node_modules/' 'coverage/' "
        "'__pycache__/' '*.pyc' >> .git/info/exclude" in sandbox.commands[0]
    )


class FakeSandbox:
    async def execute(self, command: str, timeout_seconds: int | None = None):
        assert command == (
            "cd repo && git status --porcelain -z --untracked-files=all --no-renames"
        )
        return SimpleNamespace(
            exit_code=0,
            stdout=(
                " M changed.txt\0D  deleted.txt\0?? new.txt\0"
                "?? nested/new.txt\0D  old-name.txt\0A  new-name.txt\0"
            ),
            stderr="",
        )

    async def read_file(self, path: str) -> bytes:
        return {
            "repo/changed.txt": b"changed content",
            "repo/new.txt": b"new content",
            "repo/nested/new.txt": b"nested content",
            "repo/new-name.txt": b"renamed content",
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
        "nested/new.txt": "nested content",
        "new-name.txt": "renamed content",
    }
    assert changes.deleted == ["deleted.txt", "old-name.txt"]
    assert len(FakeAgent.instances) == 1
    completion = FakeAgent.instances[0].kwargs["completion"]
    assert completion.model_dump(include={"type", "model", "api_key_env_var"}) == {
        "type": "mistral",
        "model": "test-model",
        "api_key_env_var": "MISTRAL_CLIENT_API_KEY",
    }
    kwargs = FakeAgent.instances[0].kwargs
    assert kwargs["max_iterations"] == 512
    assert kwargs["auto_compact_threshold"] == 50_000
    assert kwargs["builtins"].subagents is False
    assert kwargs["builtins"].background_processes is False
    assert len(kwargs["guardrails"]) == 1
    assert isinstance(kwargs["guardrails"][0], WorkerMemoryGuardrail)
    assert kwargs["environment"].wait_ready_timeout_seconds == 900


@pytest.mark.asyncio
async def test_runner_reports_failed_agent_error(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeAgent.instances.clear()
    monkeypatch.setattr(agents, "Agent", FakeAgent)

    async def fail_run(self, prompt: str):
        return agents.Failed(
            session_id="session",
            turn_id="turn",
            cursor="cursor",
            text=None,
            error=ProtocolError(
                message="Invalid image",
                code="completion_rejected",
                retryable=False,
                details={"status_code": 400, "reason": "invalid_image"},
            ),
        )

    monkeypatch.setattr(FakeAgent, "run", fail_run)
    runner = SandboxAgentRunner(FakeGitHub(), model="test-model")

    with pytest.raises(RuntimeError) as exc_info:
        await runner.run(
            Task(number=7, title="Example task", track="data"),
            "test prompt",
        )

    assert str(exc_info.value) == (
        "worker session failed [completion_rejected]: Invalid image "
        "(retryable=False, status_code=400, reason=invalid_image)"
    )


@pytest.mark.asyncio
async def test_runner_rejects_early_completed_result(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeAgent.instances.clear()
    monkeypatch.setattr(agents, "Agent", FakeAgent)

    async def finish_early(self, prompt: str):
        return agents.Completed(
            session_id="session",
            turn_id="turn",
            cursor="cursor",
            text="unfinished",
            output=None,
            stop_reason="iteration_limit",
        )

    monkeypatch.setattr(FakeAgent, "run", finish_early)
    runner = SandboxAgentRunner(FakeGitHub(), model="test-model")

    with pytest.raises(RuntimeError, match="worker session ended early: iteration_limit"):
        await runner.run(
            Task(number=7, title="Example task", track="data"),
            "test prompt",
        )
