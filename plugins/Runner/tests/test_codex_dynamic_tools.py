"""Exercise the actual SDK tool catalog and Codex item handling without a running server."""

import asyncio
import importlib
import sys
from pathlib import Path

import pytest


@pytest.fixture
def native(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "codex-agent"))
    for name in list(sys.modules):
        if name == "pkg" or name.startswith("pkg."):
            monkeypatch.delitem(sys.modules, name)
    return importlib.import_module("pkg.native_cli")


def test_thread_catalog_and_current_run_grants(native):
    async def run():
        from langbot_plugin.api.entities.builtin.runner import AgentInput, AgentResources

        ctx = native.RunnerContext.model_construct(run_id="test", resources=AgentResources(), input=AgentInput())
        ctx.context.available_apis.input_attachments = True
        client = native._CodexAppServerClient(None, streaming=False, approval_grant=None, approval_policy="never")
        assert client.thread_tools() == [native.ASK_USER_QUESTION_TOOL]
        client.dynamic_tools = native.AgentRunExternalTools(None, ctx)
        assert {spec["type"] for spec in client.thread_tools()} == {"function"}
        names = {spec["name"] for spec in client.thread_tools()}
        assert {"ask_user_question", "langbot_list_assets", "langbot_read_input_attachment"} <= names
        assert "langbot_call_tool" not in names
        replies = []

        async def record(request_id, result):
            replies.append(result)

        client.respond = record
        for name in ("langbot_list_assets", "langbot_call_tool", "langbot_read_input_attachment"):
            await client.handle_server_request({"id": 1, "method": "item/tool/call", "params": {"tool": name}})
        assert [reply["success"] for reply in replies] == [True, False, False]
        assert replies[0]["contentItems"][0]["type"] == "inputText"

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["dynamicToolCall", "mcpToolCall"])
def test_unphased_messages_before_tool_calls_are_progress(native, kind):
    async def run():
        client = native._CodexAppServerClient(None, streaming=False, approval_grant=None, approval_policy="never")
        await client.handle_item_notification("item/completed", {"item": {"type": "agentMessage", "text": "Checking"}})
        await client.handle_item_notification("item/started", {"item": {"type": kind}})
        for text in ["First.", "Second."]:
            await client.handle_item_notification("item/completed", {"item": {"type": "agentMessage", "text": text}})
        assert client.final_parts == ["First.", "Second."]

    asyncio.run(run())
