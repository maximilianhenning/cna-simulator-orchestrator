import base64
import os
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from mistralai import agents
from mistralai.vibe.harness.runtime.completion.providers.mistral import MistralCompletionConfig

from .github import GitHubClient
from .memory import WorkerMemoryGuardrail
from .models import Task, WorkerChanges

_UPLOAD_CHUNK_BYTES = 512 * 1024

# MistralSandbox only supports Network.none() and Network.all() — not Network.allow().
# Fine-grained host allowlisting requires BashkitSandbox or LocalDockerSandbox.
# Set CNA_WORKER_NETWORK=none to disable network (requires pre-cached npm deps and sources).
# Default is "all" since workers need npm ci and source PDF fetching.
def _get_network() -> agents.Network:
    mode = os.environ.get("CNA_WORKER_NETWORK", "all").lower()
    if mode == "none":
        return agents.Network.none()
    return agents.Network.all()


class WorkerRunner(Protocol):
    async def run(self, task: Task, prompt: str) -> WorkerChanges: ...


class _SeedHook(agents.SandboxHook):
    def __init__(self, tarball_b64: str, output_path: str) -> None:
        self.tarball_b64 = tarball_b64
        self.output_path = output_path

    async def on_create(self, ctx: agents.SandboxCallbackContext) -> None:
        payload = self.tarball_b64.encode("ascii")
        if not payload:
            raise ValueError("repository tarball is empty")
        paths: list[str] = []
        for index, offset in enumerate(range(0, len(payload), _UPLOAD_CHUNK_BYTES)):
            path = await ctx.sandbox.write_file(
                f"repo.tar.gz.b64.{index:04d}",
                payload[offset : offset + _UPLOAD_CHUNK_BYTES],
            )
            paths.append(path)
        archives = " ".join(shlex.quote(path) for path in paths)
        result = await ctx.sandbox.execute(
            f"cat {archives} | base64 -d > repo.tar.gz && "
            "mkdir -p repo && tar xzf repo.tar.gz -C repo --strip-components=1 && "
            "cd repo && git init -q && "
            "printf '%s\\n' '.cache/' 'dist/' 'node_modules/' 'coverage/' "
            "'__pycache__/' '*.pyc' >> .git/info/exclude && "
            "git add -A && "
            "git -c user.name=seed -c user.email=seed@localhost commit -qm seed",
            timeout_seconds=240,
        )
        if result.exit_code != 0:
            raise RuntimeError(f"seeding failed: {result.stderr[-500:]}")

    async def on_destroy(self, ctx: agents.SandboxCallbackContext) -> None:
        status = await ctx.sandbox.execute(
            "cd repo && git status --porcelain -z --untracked-files=all --no-renames"
        )
        if status.exit_code != 0:
            raise RuntimeError(f"collecting changes failed: {status.stderr[-500:]}")
        files: dict[str, str] = {}
        deleted: list[str] = []
        for entry in status.stdout.split("\0"):
            if len(entry) < 4:
                continue
            code, path = entry[:2], entry[3:]
            if "D" in code:
                deleted.append(path)
                continue
            content = await ctx.sandbox.read_file(f"repo/{path}")
            files[path] = content.decode()
        changes = WorkerChanges(files=files, deleted=deleted)
        Path(self.output_path).write_text(changes.model_dump_json(), encoding="utf-8")


class SandboxAgentRunner:
    def __init__(self, github: GitHubClient, model: str) -> None:
        self.github = github
        self.model = model

    async def run(self, task: Task, prompt: str) -> WorkerChanges:
        tarball = await self.github.fetch_tarball("main")
        with TemporaryDirectory(prefix="cna-worker-") as directory:
            output_path = Path(directory) / "changes.json"
            agent = agents.Agent(
                model=self.model,
                completion=MistralCompletionConfig(
                    model=self.model,
                    api_key_env_var="MISTRAL_CLIENT_API_KEY",
                ),
                name="cna-worker",
                instructions=prompt,
                max_iterations=512,
                auto_compact_threshold=50_000,
                builtins=agents.Builtins(
                    subagents=False,
                    background_processes=False,
                ),
                guardrails=[WorkerMemoryGuardrail()],
                environment=agents.MistralSandbox(
                    hooks=[
                        _SeedHook(base64.b64encode(tarball).decode(), str(output_path)),
                        agents.pattern.sandbox_hook.GitIdentity(
                            name="cna-orchestrator",
                            email="cna-orchestrator@users.noreply.github.com",
                        ),
                    ],
                    wait_ready_timeout_seconds=900,
                    network=_get_network(),
                ),
            )
            result = await agent.run(f"Work on task #{task.number}: {task.title}\n\n{task.body}")
            if isinstance(result, agents.Failed):
                details = result.error.details
                status_code = details.get("status_code") if isinstance(details, dict) else None
                reason = details.get("reason") if isinstance(details, dict) else None
                raise RuntimeError(
                    f"worker session failed [{result.error.code}]: {result.error.message} "
                    f"(retryable={result.error.retryable}, status_code={status_code}, "
                    f"reason={reason})"
                )
            if not isinstance(result, agents.Completed):
                raise RuntimeError(f"worker session did not complete: {type(result).__name__}")
            if result.stop_reason is not None:
                raise RuntimeError(f"worker session ended early: {result.stop_reason}")
            if not output_path.exists():
                raise RuntimeError("worker session ended without producing changes")
            return WorkerChanges.model_validate_json(output_path.read_text(encoding="utf-8"))
