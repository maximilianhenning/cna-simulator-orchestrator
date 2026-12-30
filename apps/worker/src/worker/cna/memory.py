import json
import re
import shlex
from pathlib import PurePosixPath

from mistralai import agents
from mistralai.vibe.harness.app_server.session import ContentBlock

MAX_TOOL_TEXT_BYTES = 64_000
MAX_IMAGE_BYTES = 1_000_000
MAX_SESSION_IMAGE_BYTES = 16_000_000
MAX_SESSION_IMAGES = 24

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
_BINARY_OUTPUT_COMMAND = re.compile(
    r"\b(?:cat|head|tail|strings|xxd|od)\b[^\n|]*"
    r"(?:\.pdf|\.png|\.jpe?g|\.webp|\.gif)(?:\b|$)",
    re.IGNORECASE,
)
_BASE64_COMMAND = re.compile(r"\bbase64\b", re.IGNORECASE)
_TRUNCATED = "\n[output truncated by worker memory policy]"
_OMITTED = "Content omitted by worker memory policy; use a smaller input."


def _truncate_text(text: str, limit: int) -> str:
    encoded = text.encode()
    if len(encoded) <= limit:
        return text
    suffix = _TRUNCATED.encode()
    if limit <= len(suffix):
        return suffix[:limit].decode(errors="ignore")
    prefix = encoded[: limit - len(suffix)].decode(errors="ignore")
    return prefix + _TRUNCATED


def _embedded_image_bytes(block: agents.ImageContentBlock) -> int:
    uri = str(block.uri)
    if not uri.startswith("data:"):
        return 0
    try:
        _, payload = uri.split(",", 1)
    except ValueError:
        return MAX_IMAGE_BYTES + 1
    return len(payload) * 3 // 4


class WorkerMemoryGuardrail(agents.Hook):
    image_count: int = 0
    image_bytes: int = 0

    async def pre_tool_call(
        self,
        ctx: agents.HookCallbackContext,
        call: agents.hook.PreToolCall,
    ) -> agents.HookDecision | None:
        if call.tool_id == "file_system.read_file":
            path = call.arguments.get("path")
            if not isinstance(path, str):
                return None
            suffix = PurePosixPath(path).suffix.lower()
            if suffix == ".pdf":
                return agents.skip(
                    "Direct PDF reads are disabled. Render only the required pages "
                    "with pdftoppm, then read the resulting small image."
                )
            if suffix in _IMAGE_SUFFIXES:
                # Resolve relative paths against repo/ — workers are instructed
                # to work inside ./repo, but sandbox.execute runs from the
                # workspace root. Without this, stat fails on relative paths
                # and the size check is silently bypassed.
                if path.startswith("/"):
                    stat_targets = [path]
                else:
                    stat_targets = [f"repo/{path}", path]
                size = None
                for target in stat_targets:
                    result = await ctx.sandbox.execute(
                        f"stat -c %s -- {shlex.quote(target)}"
                    )
                    if result.exit_code == 0:
                        try:
                            size = int(result.stdout.strip())
                            break
                        except ValueError:
                            continue
                if size is not None:
                    if (
                        size > MAX_IMAGE_BYTES
                        or self.image_count >= MAX_SESSION_IMAGES
                        or self.image_bytes + size > MAX_SESSION_IMAGE_BYTES
                    ):
                        return agents.skip(
                            "Image exceeds the worker memory budget. Resize or crop "
                            "it before reading it."
                        )
            return None
        if call.tool_id == "file_system.bash":
            command = call.arguments.get("command")
            if not isinstance(command, str):
                return None
            if _BASE64_COMMAND.search(command):
                return agents.skip(
                    "Base64 shell output is disabled because it can transfer large "
                    "binary payloads into session history. Use file tools instead."
                )
            if _BINARY_OUTPUT_COMMAND.search(command):
                return agents.skip(
                    "Direct binary-file shell output is disabled. Render a small "
                    "page image and read it with the file tool."
                )
        return None

    async def post_tool_call(
        self,
        ctx: agents.HookCallbackContext,
        result: agents.hook.PostToolCall,
    ) -> agents.hook.PostToolCallHookContinue:
        tool_result = result.tool_result
        structured = tool_result.structured_content
        structured_text = (
            json.dumps(structured, ensure_ascii=False)
            if structured is not None
            else None
        )
        remaining = MAX_TOOL_TEXT_BYTES
        sanitized: list[ContentBlock] = []

        def add_text(text: str) -> None:
            nonlocal remaining
            if remaining <= 0:
                return
            shortened = _truncate_text(text, remaining)
            sanitized.append(agents.TextContentBlock(text=shortened))
            remaining -= len(shortened.encode())

        if (
            structured_text is not None
            and len(structured_text.encode()) > MAX_TOOL_TEXT_BYTES
        ):
            if not tool_result.content:
                add_text(structured_text)
            structured = None

        for block in tool_result.content:
            if isinstance(block, agents.TextContentBlock):
                add_text(block.text)
                continue
            if isinstance(block, agents.ImageContentBlock):
                size = _embedded_image_bytes(block)
                if (
                    size > MAX_IMAGE_BYTES
                    or self.image_count >= MAX_SESSION_IMAGES
                    or self.image_bytes + size > MAX_SESSION_IMAGE_BYTES
                ):
                    add_text(
                        "Image omitted by worker memory policy. Resize or crop it "
                        "before reading it."
                    )
                    continue
                sanitized.append(block)
                self.image_count += 1
                self.image_bytes += size
                continue
            add_text(_OMITTED)

        return agents.hook.PostToolCallHookContinue(
            tool_result=tool_result.model_copy(
                update={"content": sanitized, "structured_content": structured}
            )
        )
