import os
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from mistralai import agents
from mistralai.vibe.harness.runtime.completion.providers.mistral import MistralCompletionConfig

from .github import GitHubClient
from .memory import WorkerMemoryGuardrail
from .models import Task, WorkerChanges, WORKER_SESSION_TIMEOUT_SECONDS

# S1 PDF: 192-page complete rulebook with all maps, charts, and rules.
S1_PDF_URL = "https://www.spigames.net/PDFv2/CampaignNorthAfrica.pdf"

# Map section → S1 PDF page number (1-indexed).
MAP_SECTION_PAGES = {"a": 188, "b": 189, "c": 190, "d": 191, "e": 192}
TERRAIN_KEY_PAGE = 188  # TERRAIN KEY is printed on the Map A page

# Data task chart page ranges in S1 PDF (1-indexed, inclusive).
# Common charts (CP costs, initiative, combat): 96-111
# Commonwealth charts (OA, characteristics, production): 112-143
# Axis charts (OA, characteristics, aircraft): 144-179
DATA_CHART_PAGES = {
    "common": list(range(96, 112)),       # CP costs, initiative, universal CRTs
    "commonwealth": list(range(112, 144)), # Commonwealth OA and characteristics
    "axis": list(range(144, 180)),         # Axis OA and characteristics
}

# MistralSandbox only supports Network.none() and Network.all() — not Network.allow().
# Set CNA_WORKER_NETWORK=none to disable network (requires pre-cached npm deps and sources).
def _get_network() -> agents.Network:
    mode = os.environ.get("CNA_WORKER_NETWORK", "all").lower()
    if mode == "none":
        return agents.Network.none()
    return agents.Network.all()


class WorkerRunner(Protocol):
    async def run(self, task: Task, prompt: str) -> WorkerChanges: ...


class _SeedHook(agents.SandboxHook):
    def __init__(
        self,
        clone_url: str,
        ref: str,
        output_path: str,
        task_track: str = "",
        task_body: str = "",
    ) -> None:
        self.clone_url = clone_url
        self.ref = ref
        self.output_path = output_path
        self.task_track = task_track
        self.task_body = task_body

    async def on_create(self, ctx: agents.SandboxCallbackContext) -> None:
        # Clone directly from GitHub (public repo). Git's packfile transfer
        # over a single connection is far faster than the old approach of
        # base64-encoding a tarball and uploading it in 512KB chunks
        # (~92 round-trips for a 35MB repo). Falls back to the default branch
        # if the ref is gone (e.g., a stale checkpoint-resume branch deleted).
        #
        # Use a RELATIVE path (repo, not /repo) so the clone lands in the
        # sandbox workspace — the same directory on_destroy and the worker
        # prompts resolve against. An absolute /repo at the filesystem root
        # is not writable in current sandbox images (Permission denied).
        clone_cmd = (
            f"rm -rf repo; "
            f"git clone --depth 1 --branch {shlex.quote(self.ref)} "
            f"{shlex.quote(self.clone_url)} repo 2>/dev/null || "
            f"(rm -rf repo && git clone --depth 1 {shlex.quote(self.clone_url)} repo) && "
            "cd repo && "
            "printf '%s\\n' '.cache/' 'dist/' 'node_modules/' 'coverage/' "
            "'__pycache__/' '*.pyc' >> .git/info/exclude"
        )
        result = await ctx.sandbox.execute(clone_cmd, timeout_seconds=300)
        if result.exit_code != 0:
            raise RuntimeError(f"clone failed: {result.stderr[-500:]}")

        # Pre-install dependencies so the worker starts with node_modules ready
        # instead of spending session time on npm ci. Capped at 120s so a slow
        # network can't stall every worker's seed. Non-fatal: the worker falls
        # back to running npm ci itself if this fails or times out. node_modules
        # is gitignored so it never pollutes change collection.
        await ctx.sandbox.execute(
            "cd repo && timeout 120 npm ci --no-audit --no-fund >/tmp/npm-ci.log 2>&1; "
            "tail -3 /tmp/npm-ci.log",
            timeout_seconds=150,
        )

        # Pre-render source pages for map and data tasks so workers start
        # with rendered images instead of spending session time on PDF I/O.
        if self.task_track.startswith("map"):
            await self._pre_render_pages(ctx, self._map_pages())
        elif self.task_track.startswith("data"):
            await self._pre_render_pages(ctx, self._data_pages())

    def _map_pages(self) -> list[int]:
        """Determine which S1 PDF pages to pre-render for a map task."""
        section = ""
        if "section-" in self.task_track:
            section = self.task_track.split("section-")[-1][:1].lower()
        pages = [TERRAIN_KEY_PAGE]
        if section and section in MAP_SECTION_PAGES:
            pages.append(MAP_SECTION_PAGES[section])
        return pages

    def _data_pages(self) -> list[int]:
        """Determine which S1 PDF pages to pre-render for a data task.

        Page images are no longer committed, so every page rendered here costs
        PDF download + render time in the seed. Render ONLY the pages the task
        body cites (e.g., 'S1 PDF 168') to keep the seed fast. Fall back to the
        common charts range (96-111) only when the body cites no specific pages.
        The worker renders any additional pages it needs mid-session.
        """
        import re

        cited: set[int] = set()
        for match in re.finditer(r"S1 PDF (\d+)(?:\s*[-–]\s*(\d+))?", self.task_body):
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else start
            # Cap range size to avoid huge renders from greedy matches.
            if 1 <= start <= 192 and 1 <= end <= 192 and (end - start) <= 20:
                cited.update(range(start, end + 1))
        if cited:
            return sorted(cited)
        return list(DATA_CHART_PAGES["common"])

    async def _pre_render_pages(
        self, ctx: agents.SandboxCallbackContext, pages: list[int]
    ) -> None:
        """Render the needed source pages from the S1 PDF into .cache/sources/.

        Page images are no longer committed to the repo (binding provenance rule:
        never commit page images). The PDF is ~128MB and downloads in ~20s, so we
        render the task's pages on demand here so the worker starts with them ready.
        Non-fatal: the worker can render pages itself if this fails.
        """
        if not pages:
            return

        page_list = " ".join(str(p) for p in pages)
        render_cmd = (
            f"REPO_DIR=\"$(pwd)/repo\" && "
            f"mkdir -p \"$REPO_DIR/.cache/sources\" /tmp/sources && cd /tmp/sources && "
            f"curl -sL --max-time 180 -o s1.pdf {shlex.quote(S1_PDF_URL)} && "
            f"for p in {page_list}; do "
            f"pdftoppm -png -r 150 -f $p -l $p s1.pdf page-$p; "
            f"done && "
            f"cp /tmp/sources/page-*.png \"$REPO_DIR/.cache/sources/\" && "
            f"echo 'Rendered pages:' && ls \"$REPO_DIR/.cache/sources/\""
        )
        result = await ctx.sandbox.execute(render_cmd, timeout_seconds=300)
        if result.exit_code != 0:
            # Non-fatal: the worker can still download and render sources itself.
            pass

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
        output_path = Path(self.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(changes.model_dump_json(), encoding="utf-8")


class SandboxAgentRunner:
    def __init__(self, github: GitHubClient, model: str) -> None:
        self.github = github
        self.model = model

    async def run(self, task: Task, prompt: str, resume_ref: str | None = None) -> WorkerChanges:
        # When resuming from a previous attempt, seed from the PR branch so
        # previous work is already applied. Git status will only show new changes.
        ref = resume_ref or "main"
        clone_url = f"https://github.com/{self.github.repo}.git"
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
                        _SeedHook(clone_url, ref, str(output_path), task.track, task.body),
                        agents.pattern.sandbox_hook.GitIdentity(
                            name="cna-orchestrator",
                            email="cna-orchestrator@users.noreply.github.com",
                        ),
                    ],
                    wait_ready_timeout_seconds=900,
                    network=_get_network(),
                ),
            )
            result = await agent.run(
                f"Work on task #{task.number}: {task.title}\n\n{task.body}",
                timeout=WORKER_SESSION_TIMEOUT_SECONDS,
            )
            if isinstance(result, agents.Running | agents.Blocked):
                await agent.session(result.session_id).cancel()
            # Prefer returning collected changes over discarding them due to a
            # stop_reason. on_destroy writes output_path when the sandbox shuts
            # down, even on an early stop (e.g., iteration_limit) — that work is
            # valuable and gated by pre-merge review + CI, so don't throw it away.
            # Only raise on stop_reason when NO changes were collected.
            if output_path.exists():
                return WorkerChanges.model_validate_json(output_path.read_text(encoding="utf-8"))
            if isinstance(result, agents.Failed):
                details = result.error.details
                status_code = details.get("status_code") if isinstance(details, dict) else None
                reason = details.get("reason") if isinstance(details, dict) else None
                raise RuntimeError(
                    f"worker session failed [{result.error.code}]: {result.error.message} "
                    f"(retryable={result.error.retryable}, status_code={status_code}, "
                    f"reason={reason})"
                )
            if isinstance(result, agents.Running):
                raise RuntimeError("worker session timed out without producing changes")
            if isinstance(result, agents.Blocked):
                raise RuntimeError("worker session blocked without producing changes")
            if not isinstance(result, agents.Completed):
                raise RuntimeError(f"worker session did not complete: {type(result).__name__}")
            if result.stop_reason is not None:
                raise RuntimeError(f"worker session ended early: {result.stop_reason}")
            raise RuntimeError("worker session ended without producing changes")
