import json

import pytest

from clink import get_registry
from clink.agents import AgentOutput
from clink.agents.codex import CodexAgent
from clink.agents.gemini import GeminiAgent
from clink.parsers.base import ParsedCLIResponse
from clink.parsers.claude import ClaudeJSONParser
from tools.clink import MAX_RESPONSE_CHARS, CLinkTool
from utils import conversation_memory as cm


@pytest.mark.asyncio
async def test_clink_tool_execute(monkeypatch):
    tool = CLinkTool()

    async def fake_run(**kwargs):
        return AgentOutput(
            parsed=ParsedCLIResponse(content="Hello from Gemini", metadata={"model_used": "gemini-2.5-pro"}),
            sanitized_command=["gemini", "-o", "json"],
            returncode=0,
            stdout='{"response": "Hello from Gemini"}',
            stderr="",
            duration_seconds=0.42,
            parser_name="gemini_json",
            output_file_content=None,
        )

    class DummyAgent:
        async def run(self, **kwargs):
            return await fake_run(**kwargs)

    def fake_create_agent(client):
        return DummyAgent()

    monkeypatch.setattr("tools.clink.create_agent", fake_create_agent)

    arguments = {
        "prompt": "Summarize the project",
        "cli_name": "gemini",
        "role": "default",
        "absolute_file_paths": [],
        "images": [],
    }

    results = await tool.execute(arguments)
    assert len(results) == 1

    payload = json.loads(results[0].text)
    assert payload["status"] in {"success", "continuation_available"}
    assert "Hello from Gemini" in payload["content"]
    metadata = payload.get("metadata", {})
    assert metadata.get("cli_name") == "gemini"
    assert metadata.get("command") == ["gemini", "-o", "json"]


def test_registry_lists_roles():
    registry = get_registry()
    clients = registry.list_clients()
    assert {"codex", "gemini"}.issubset(set(clients))
    roles = registry.list_roles("gemini")
    assert "default" in roles
    assert "default" in registry.list_roles("codex")
    codex_client = registry.get_client("codex")
    # Verify codex uses --enable web_search_request (not --search which is unsupported by exec)
    assert codex_client.config_args == [
        "--json",
        "--dangerously-bypass-approvals-and-sandbox",
        "--enable",
        "web_search_request",
    ]


@pytest.mark.asyncio
async def test_clink_tool_defaults_to_first_cli(monkeypatch):
    tool = CLinkTool()

    async def fake_run(**kwargs):
        return AgentOutput(
            parsed=ParsedCLIResponse(content="Default CLI response", metadata={"events": ["foo"]}),
            sanitized_command=["gemini"],
            returncode=0,
            stdout='{"response": "Default CLI response"}',
            stderr="",
            duration_seconds=0.1,
            parser_name="gemini_json",
            output_file_content=None,
        )

    class DummyAgent:
        async def run(self, **kwargs):
            return await fake_run(**kwargs)

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    arguments = {
        "prompt": "Hello",
        "absolute_file_paths": [],
        "images": [],
    }

    result = await tool.execute(arguments)
    payload = json.loads(result[0].text)
    metadata = payload.get("metadata", {})
    assert metadata.get("cli_name") == tool._default_cli_name
    assert metadata.get("events_removed_for_normal") is True


@pytest.mark.asyncio
async def test_clink_tool_truncates_large_output(monkeypatch):
    tool = CLinkTool()

    summary_section = "<SUMMARY>This is the condensed summary.</SUMMARY>"
    long_text = "A" * (MAX_RESPONSE_CHARS + 500) + summary_section

    async def fake_run(**kwargs):
        return AgentOutput(
            parsed=ParsedCLIResponse(content=long_text, metadata={"events": ["event1", "event2"], "raw": long_text}),
            sanitized_command=["codex"],
            returncode=0,
            stdout="{}",
            stderr="",
            duration_seconds=0.2,
            parser_name="codex_jsonl",
            output_file_content=None,
        )

    class DummyAgent:
        async def run(self, **kwargs):
            return await fake_run(**kwargs)

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    arguments = {
        "prompt": "Summarize",
        "cli_name": tool._default_cli_name,
        "absolute_file_paths": [],
        "images": [],
    }

    result = await tool.execute(arguments)
    payload = json.loads(result[0].text)
    assert payload["status"] in {"success", "continuation_available"}
    assert payload["content"].strip() == "This is the condensed summary."
    metadata = payload.get("metadata", {})
    assert metadata.get("output_summarized") is True
    assert metadata.get("events_removed_for_normal") is True
    assert metadata.get("output_original_length") == len(long_text)
    assert "raw" not in metadata


@pytest.mark.asyncio
async def test_clink_tool_truncates_without_summary(monkeypatch):
    tool = CLinkTool()

    long_text = "B" * (MAX_RESPONSE_CHARS + 1000)

    async def fake_run(**kwargs):
        return AgentOutput(
            parsed=ParsedCLIResponse(content=long_text, metadata={"events": ["event"]}),
            sanitized_command=["codex"],
            returncode=0,
            stdout="{}",
            stderr="",
            duration_seconds=0.2,
            parser_name="codex_jsonl",
            output_file_content=long_text,
        )

    class DummyAgent:
        async def run(self, **kwargs):
            return await fake_run(**kwargs)

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    arguments = {
        "prompt": "Summarize",
        "cli_name": tool._default_cli_name,
        "absolute_file_paths": [],
        "images": [],
    }

    result = await tool.execute(arguments)
    payload = json.loads(result[0].text)
    assert payload["status"] in {"success", "continuation_available"}
    assert "exceeding the configured clink limit" in payload["content"]
    metadata = payload.get("metadata", {})
    assert metadata.get("output_truncated") is True
    assert metadata.get("events_removed_for_normal") is True
    assert metadata.get("output_original_length") == len(long_text)
    assert "raw_output_file" not in metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("summary", ["", "<SUMMARY>short</SUMMARY>"], ids=["truncated", "summarized"])
async def test_clink_tool_capped_array_output_leaves_no_raw_copy_in_metadata(monkeypatch, summary):
    tool = CLinkTool()
    long_text = "B" * (MAX_RESPONSE_CHARS + 1000)
    stdout = json.dumps([{"type": "system"}, {"type": "result", "result": long_text + summary}])
    parsed = ClaudeJSONParser().parse(stdout, "")

    class DummyAgent:
        async def run(self, **kwargs):
            return AgentOutput(
                parsed=parsed,
                sanitized_command=["claude"],
                returncode=0,
                stdout=stdout,
                stderr="",
                duration_seconds=0.2,
                parser_name="claude_json",
                output_file_content=None,
            )

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    result = await tool.execute(
        {"prompt": "p", "cli_name": tool._default_cli_name, "absolute_file_paths": [], "images": []}
    )
    metadata = json.loads(result[0].text)["metadata"]

    assert "raw_events" not in metadata
    assert long_text not in json.dumps(metadata)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"status": "planned"}', '{"status": "planned"}'),
        ("C" * MAX_RESPONSE_CHARS, "C" * MAX_RESPONSE_CHARS),
        ("C<SUMMARY>" + "D" * (MAX_RESPONSE_CHARS + 10) + "</SUMMARY>", "D" * MAX_RESPONSE_CHARS),
    ],
    ids=["json-only", "exactly-at-limit", "oversize-summary"],
)
async def test_clink_tool_thread_full_note_stays_out_of_the_content(monkeypatch, content, expected):
    tool = CLinkTool()

    class DummyAgent:
        async def run(self, **kwargs):
            return AgentOutput(
                parsed=ParsedCLIResponse(content=content, metadata={}),
                sanitized_command=["codex"],
                returncode=0,
                stdout="{}",
                stderr="",
                duration_seconds=0.2,
                parser_name="codex_jsonl",
                output_file_content=None,
            )

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())
    monkeypatch.setattr(cm, "MAX_CONVERSATION_TURNS", 2)
    thread_id = cm.create_thread("clink", {"prompt": "first"})
    cm.add_turn(thread_id, "user", "one", tool_name="clink")
    cm.add_turn(thread_id, "assistant", "two", tool_name="clink")

    result = await tool.execute(
        {
            "prompt": "p",
            "cli_name": tool._default_cli_name,
            "absolute_file_paths": [],
            "images": [],
            "continuation_id": thread_id,
        }
    )
    payload = json.loads(result[0].text)

    assert payload["content"] == expected
    assert payload["metadata"]["thread_full"] == cm.thread_full_note()
    assert not payload.get("continuation_offer")


@pytest.mark.asyncio
async def test_clink_tool_capped_error_output_leaves_no_copy_in_metadata(monkeypatch):
    tool = CLinkTool()
    error = "E" * (MAX_RESPONSE_CHARS + 1000)

    class DummyAgent:
        async def run(self, **kwargs):
            return AgentOutput(
                parsed=ParsedCLIResponse(content=error, metadata={"errors": [error], "cli_error_payload": error}),
                sanitized_command=["codex"],
                returncode=1,
                stdout="",
                stderr="",
                duration_seconds=0.2,
                parser_name="codex_jsonl",
                output_file_content=None,
            )

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    result = await tool.execute(
        {"prompt": "p", "cli_name": tool._default_cli_name, "absolute_file_paths": [], "images": []}
    )
    metadata = json.loads(result[0].text)["metadata"]

    assert error not in json.dumps(metadata)
    assert "cli_error_payload" not in metadata


@pytest.mark.asyncio
async def test_clink_tool_capped_recovered_gemini_error_leaves_no_stderr_copy(monkeypatch):
    tool = CLinkTool()
    message = "E" * (MAX_RESPONSE_CHARS * 2)
    recovered = GeminiAgent(tool._registry.get_client("gemini"))._recover_from_error(
        returncode=1,
        stdout="",
        stderr=json.dumps({"error": {"code": 500, "message": message}}),
        sanitized_command=["gemini"],
        duration_seconds=0.2,
        output_file_content=None,
    )

    class DummyAgent:
        async def run(self, **kwargs):
            return recovered

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    result = await tool.execute({"prompt": "p", "cli_name": "gemini", "absolute_file_paths": [], "images": []})
    metadata = json.loads(result[0].text)["metadata"]

    assert message not in json.dumps(metadata)
    assert len(metadata["stderr"]) <= MAX_RESPONSE_CHARS // 2


@pytest.mark.asyncio
async def test_clink_tool_capped_codex_failure_keeps_its_short_reason(monkeypatch):
    tool = CLinkTool()
    stdout = "\n".join(
        json.dumps(event)
        for event in [
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "P" * (MAX_RESPONSE_CHARS + 1000)},
            },
            {"type": "error", "message": "stream disconnected"},
        ]
    )
    recovered = CodexAgent(tool._registry.get_client("codex"))._recover_from_error(
        returncode=1,
        stdout=stdout,
        stderr="quota exhausted",
        sanitized_command=["codex"],
        duration_seconds=0.2,
        output_file_content=None,
    )

    class DummyAgent:
        async def run(self, **kwargs):
            return recovered

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    result = await tool.execute({"prompt": "p", "cli_name": "codex", "absolute_file_paths": [], "images": []})
    metadata = json.loads(result[0].text)["metadata"]

    assert metadata["output_truncated"] is True
    assert metadata["errors"] == ["stream disconnected"]
    assert metadata["stderr"] == "quota exhausted"


@pytest.mark.asyncio
async def test_clink_tool_capped_recovered_error_keeps_its_message(monkeypatch):
    tool = CLinkTool()
    recovered = GeminiAgent(tool._registry.get_client("gemini"))._recover_from_error(
        returncode=1,
        stdout=json.dumps({"error": {"code": 1, "message": "File not found: photo.png"}}),
        stderr="loading...\n" * 2500,
        sanitized_command=["gemini"],
        duration_seconds=0.2,
        output_file_content=None,
    )

    class DummyAgent:
        async def run(self, **kwargs):
            return recovered

    monkeypatch.setattr("tools.clink.create_agent", lambda client: DummyAgent())

    result = await tool.execute({"prompt": "p", "cli_name": "gemini", "absolute_file_paths": [], "images": []})
    payload = json.loads(result[0].text)

    assert payload["metadata"]["output_truncated"] is True
    assert payload["metadata"]["cli_error_message"] == "File not found: photo.png"
    assert "cli_error_payload" not in payload["metadata"]
