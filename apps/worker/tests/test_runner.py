from types import SimpleNamespace

import pytest
from mistralai import agents
from mistralai.vibe_agents.sdk.client.protocol_errors import ProtocolError

from worker.cna.memory import WorkerMemoryGuardrail
from worker.cna.models import Task, WORKER_SESSION_TIMEOUT_SECONDS
from worker.cna.runner import SandboxAgentRunner, _SeedHook


def test_seed_hook_round_trip_uses_json_constructor_arguments(tmp_path) -> None:
    output_path = tmp_path / "changes.json"
    hook = _SeedHook(
        "https://github.com/maximilianhenning/cna-simulator.git",
        "main",
        str(output_path),
        "data",
        "Source: S1 PDF 168",
    )

    restored = _SeedHook.from_unified_state(hook.serialize_unified()["state"])

    assert restored.clone_url == "https://github.com/maximilianhenning/cna-simulator.git"
    assert restored.ref == "main"
    assert restored.output_path == str(output_path)
    assert restored.task_track == "data"
    assert restored.task_body == "Source: S1 PDF 168"


class FakeSeedSandbox:
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def execute(self, command: str, timeout_seconds: int | None = None):
        self.commands.append(command)
        return SimpleNamespace(exit_code=0, stdout="", stderr="")


@pytest.mark.asyncio
async def test_seed_hook_clones_repo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = FakeSeedSandbox()
    hook = _SeedHook(
        "https://github.com/maximilianhenning/cna-simulator.git",
        "main",
        "/tmp/changes.json",
    )

    await hook.on_create(SimpleNamespace(sandbox=sandbox))

    clone_cmd = sandbox.commands[0]
    assert "git clone --depth 1 --branch main" in clone_cmd
    assert "https://github.com/maximilianhenning/cna-simulator.git" in clone_cmd
    assert "rm -rf repo" in clone_cmd
    assert (
        "printf '%s\\n' '.cache/' 'dist/' 'node_modules/' 'coverage/' "
        "'__pycache__/' '*.pyc' >> .git/info/exclude" in clone_cmd
    )


@pytest.mark.asyncio
async def test_seed_hook_clone_falls_back_to_default_branch() -> None:
    sandbox = FakeSeedSandbox()
    hook = _SeedHook(
        "https://github.com/maximilianhenning/cna-simulator.git",
        "cna/deleted-branch",
        "/tmp/changes.json",
    )

    await hook.on_create(SimpleNamespace(sandbox=sandbox))

    clone_cmd = sandbox.commands[0]
    # Fallback: if the named branch is gone, clone the default branch.
    assert "||" in clone_cmd
    assert "git clone --depth 1 https://github.com/maximilianhenning/cna-simulator.git repo" in clone_cmd


def test_data_pages_extracts_task_body_references() -> None:
    hook = _SeedHook(
        "https://github.com/maximilianhenning/cna-simulator.git",
        "main",
        "/tmp/changes.json",
        "data",
        "Primary S1 PDF 168; duplicate S6.5 PDF 23. Also see S1 PDF 170-172.",
    )
    pages = hook._data_pages()
    # Only the cited S1 pages are rendered (lean seed); common range NOT added.
    assert pages == [168, 170, 171, 172]
    # S6.5 PDF 23 must NOT be extracted (only S1 PDF references).
    assert 23 not in pages


def test_data_pages_falls_back_to_common_range_when_body_cites_none() -> None:
    hook = _SeedHook(
        "https://github.com/maximilianhenning/cna-simulator.git",
        "main",
        "/tmp/changes.json",
        "data",
        "Transcribe the chart with source attribution.",
    )
    pages = hook._data_pages()
    # No S1 PDF references in body -> fall back to common charts range 96-111.
    assert pages == list(range(96, 112))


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


@pytest.mark.asyncio
async def test_seed_hook_creates_missing_output_directory(tmp_path) -> None:
    output_path = tmp_path / "missing" / "changes.json"
    hook = _SeedHook(
        "https://github.com/maximilianhenning/cna-simulator.git",
        "main",
        str(output_path),
    )

    await hook.on_destroy(SimpleNamespace(sandbox=FakeSandbox()))

    assert output_path.exists()


class FakeAgent:
    instances = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.environment = kwargs["environment"]
        self.timeout = None
        FakeAgent.instances.append(self)

    async def run(self, prompt: str, timeout: float | None = None):
        assert "Work on task #7: Example task" in prompt
        self.timeout = timeout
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
    repo = "maximilianhenning/cna-simulator"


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
    assert FakeAgent.instances[0].timeout == WORKER_SESSION_TIMEOUT_SECONDS
    assert kwargs["max_iterations"] == 512
    assert kwargs["auto_compact_threshold"] == 50_000
    assert kwargs["builtins"].subagents is False
    assert kwargs["builtins"].background_processes is False
    assert len(kwargs["guardrails"]) == 1
    assert isinstance(kwargs["guardrails"][0], WorkerMemoryGuardrail)
    assert kwargs["environment"].wait_ready_timeout_seconds == 900


@pytest.mark.asyncio
async def test_runner_cancels_timed_out_session_and_collects_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeAgent.instances.clear()
    cancelled = []

    class RunningAgent(FakeAgent):
        async def run(self, prompt: str, timeout: float | None = None):
            self.timeout = timeout
            return agents.Running(
                session_id="session",
                turn_id="turn",
                cursor="cursor",
                text=None,
            )

        def session(self, session_id: str):
            assert session_id == "session"

            async def cancel() -> None:
                cancelled.append(True)
                hook = self.environment.hooks[0]
                restored = _SeedHook.from_unified_state(hook.serialize_unified()["state"])
                await restored.on_destroy(SimpleNamespace(sandbox=FakeSandbox()))

            return SimpleNamespace(cancel=cancel)

    monkeypatch.setattr(agents, "Agent", RunningAgent)
    runner = SandboxAgentRunner(FakeGitHub(), model="test-model")

    changes = await runner.run(
        Task(number=7, title="Example task", track="data"),
        "test prompt",
    )

    assert cancelled == [True]
    assert changes.files["changed.txt"] == "changed content"
    assert RunningAgent.instances[0].timeout == WORKER_SESSION_TIMEOUT_SECONDS


@pytest.mark.asyncio
async def test_runner_reports_failed_agent_error(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeAgent.instances.clear()
    monkeypatch.setattr(agents, "Agent", FakeAgent)

    async def fail_run(self, prompt: str, timeout: float | None = None):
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

    async def finish_early(self, prompt: str, timeout: float | None = None):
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
