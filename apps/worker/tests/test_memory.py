from types import SimpleNamespace

import pytest
from mistralai import agents
from mistralai.vibe.harness.runtime.completion.providers.mistral import MistralCompletionConfig

from worker.cna.memory import (
    MAX_IMAGE_BYTES,
    MAX_SESSION_IMAGES,
    MAX_TOOL_TEXT_BYTES,
    WorkerMemoryGuardrail,
)


def test_agent_accepts_memory_guardrail() -> None:
    agent = agents.Agent(
        model="mistral-large-4",
        completion=MistralCompletionConfig(
            model="mistral-large-4",
            api_key_env_var="MISTRAL_CLIENT_API_KEY",
        ),
        max_iterations=128,
        auto_compact_threshold=50_000,
        builtins=agents.Builtins(subagents=False, background_processes=False),
        guardrails=[WorkerMemoryGuardrail()],
        environment=agents.MistralSandbox(network=agents.Network.all()),
    )

    assert agent.max_iterations == 128
    assert agent.auto_compact_threshold == 50_000
    assert isinstance(agent._bundle.harness.guardrails[0], WorkerMemoryGuardrail)


def pre_call(tool_id: str, arguments: dict) -> agents.hook.PreToolCall:
    return agents.hook.PreToolCall(
        turn_id="turn",
        tool_name=tool_id,
        tool_id=tool_id,
        tool_call_id="call",
        arguments=arguments,
    )


def post_call(tool_result: agents.ToolResult) -> agents.hook.PostToolCall:
    return agents.hook.PostToolCall(
        turn_id="turn",
        tool_name="file_system.bash",
        tool_id="file_system.bash",
        tool_call_id="call",
        arguments={"command": "test"},
        tool_result=tool_result,
    )


@pytest.mark.asyncio
async def test_direct_pdf_and_binary_shell_reads_are_rejected() -> None:
    guardrail = WorkerMemoryGuardrail()
    context = SimpleNamespace()

    pdf = await guardrail.pre_tool_call(
        context, pre_call("file_system.read_file", {"path": "repo/source.pdf"})
    )
    base64 = await guardrail.pre_tool_call(
        context,
        pre_call("file_system.bash", {"command": "base64 repo/page.png"}),
    )
    binary = await guardrail.pre_tool_call(
        context,
        pre_call("file_system.bash", {"command": "cat repo/source.pdf"}),
    )

    assert pdf is not None and pdf.kind == "skip"
    assert base64 is not None and base64.kind == "skip"
    assert binary is not None and binary.kind == "skip"


@pytest.mark.asyncio
async def test_large_image_is_rejected_before_read() -> None:
    class Sandbox:
        async def execute(self, command: str):
            assert command == "stat -c %s -- repo/page.png"
            return SimpleNamespace(exit_code=0, stdout=str(MAX_IMAGE_BYTES + 1))

    guardrail = WorkerMemoryGuardrail()
    decision = await guardrail.pre_tool_call(
        SimpleNamespace(sandbox=Sandbox()),
        pre_call("file_system.read_file", {"path": "repo/page.png"}),
    )

    assert decision is not None and decision.kind == "skip"


@pytest.mark.asyncio
async def test_tool_text_is_truncated_to_the_byte_budget() -> None:
    guardrail = WorkerMemoryGuardrail()
    result = await guardrail.post_tool_call(
        SimpleNamespace(),
        post_call(
            agents.ToolResult(
                content=[agents.TextContentBlock(text="x" * (MAX_TOOL_TEXT_BYTES + 1))]
            )
        ),
    )

    text = result.tool_result.content[0]
    assert isinstance(text, agents.TextContentBlock)
    assert len(text.text.encode()) <= MAX_TOOL_TEXT_BYTES
    assert text.text.endswith("[output truncated by worker memory policy]")


@pytest.mark.asyncio
async def test_large_structured_output_becomes_bounded_text() -> None:
    guardrail = WorkerMemoryGuardrail()
    result = await guardrail.post_tool_call(
        SimpleNamespace(),
        post_call(
            agents.ToolResult(
                structured_content={"value": "x" * (MAX_TOOL_TEXT_BYTES + 1)}
            )
        ),
    )

    assert result.tool_result.structured_content is None
    assert len(result.tool_result.content) == 1
    text = result.tool_result.content[0]
    assert isinstance(text, agents.TextContentBlock)
    assert len(text.text.encode()) <= MAX_TOOL_TEXT_BYTES


@pytest.mark.asyncio
async def test_image_count_and_size_budgets_are_enforced() -> None:
    large_image = agents.ImageContentBlock.from_bytes(
        b"x" * (MAX_IMAGE_BYTES + 1), media_type="image/png"
    )
    guardrail = WorkerMemoryGuardrail()
    large_result = await guardrail.post_tool_call(
        SimpleNamespace(),
        post_call(agents.ToolResult(content=[large_image])),
    )

    assert guardrail.image_count == 0
    assert isinstance(large_result.tool_result.content[0], agents.TextContentBlock)

    guardrail.image_count = MAX_SESSION_IMAGES
    small_image = agents.ImageContentBlock.from_bytes(b"small", media_type="image/png")
    count_result = await guardrail.post_tool_call(
        SimpleNamespace(),
        post_call(agents.ToolResult(content=[small_image])),
    )

    assert isinstance(count_result.tool_result.content[0], agents.TextContentBlock)
