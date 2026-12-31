"""A reply the thread cannot hold goes out without a continuation.

``add_turn`` returns False once a thread holds ``MAX_CONVERSATION_TURNS`` turns.
Both tool bases used to ignore that and still hand back a ``continuation_id``
the next step could not restore state from. Now the reply keeps the model's
content, drops the continuation, and says the thread is full.
"""

import json
from unittest.mock import patch

import pytest

import server
import utils.conversation_memory as cm
from tests.mock_helpers import create_mock_provider
from tools.chat import ChatTool
from tools.thinkdeep import ThinkDeepTool
from utils.conversation_memory import add_turn, create_thread, thread_full_note
from utils.model_context import ModelContext


def _full_thread(tool_name: str, turns: int) -> str:
    thread_id = create_thread(tool_name, {"prompt": "first"})
    for index in range(turns):
        add_turn(thread_id, "user" if index % 2 == 0 else "assistant", f"turn {index}", tool_name=tool_name)
    return thread_id


class TestWorkflowTurnCap:
    def _store(self, thread_id: str) -> dict:
        tool = ThinkDeepTool()
        request = tool.get_workflow_request_model()(
            step="look", step_number=1, total_steps=1, next_step_required=False, findings="f"
        )
        response_data = {"status": "thinkdeep_complete", "continuation_id": thread_id}
        tool.store_conversation_turn(thread_id, response_data, request)
        return response_data

    def test_full_thread_loses_its_continuation_and_says_why(self):
        with patch.object(cm, "MAX_CONVERSATION_TURNS", 2):
            response_data = self._store(_full_thread("thinkdeep", 2))
            note = thread_full_note()

        assert "continuation_id" not in response_data
        assert response_data["thread_full"] == note
        assert "2-turn limit" in note

    def test_thread_below_the_cap_keeps_its_continuation(self):
        thread_id = _full_thread("thinkdeep", 2)

        response_data = self._store(thread_id)

        assert response_data["continuation_id"] == thread_id
        assert "thread_full" not in response_data
        assert len(cm.get_thread(thread_id).turns) == 3


class TestConsensusTurnCap:
    """Consensus builds its own offer after storing the turn; it must follow the same rule."""

    async def _step_one(self):
        from tools.consensus import ConsensusTool

        tool = ConsensusTool()
        consulted = {"model": "flash", "status": "success", "verdict": "fine", "metadata": {"provider": "google"}}
        arguments = {
            "step": "Should we do it?",
            "step_number": 1,
            "total_steps": 1,
            "next_step_required": False,
            "findings": "none yet",
            "models": [{"model": "flash", "stance": "neutral"}],
        }
        with patch.object(tool, "_consult_model", return_value=dict(consulted)):
            result = await tool.execute_workflow(arguments)
        return json.loads(result[0].text)

    @pytest.mark.asyncio
    async def test_full_thread_gets_no_offer(self):
        with patch.object(cm, "MAX_CONVERSATION_TURNS", 1):
            payload = await self._step_one()
            note = thread_full_note()

        assert payload["thread_full"] == note
        assert "continuation_offer" not in payload
        assert "continuation_id" not in payload

    @pytest.mark.asyncio
    async def test_thread_below_the_cap_keeps_its_offer(self):
        payload = await self._step_one()

        assert "thread_full" not in payload
        assert payload["continuation_offer"]["continuation_id"]


class TestUnsavedStepTellsTheCallerToStartOver:
    """The server builds a new tool per call, so a later step without an id has no state to go on."""

    @pytest.mark.parametrize("tool_name", ["consensus", "debug", "docgen", "planner", "thinkdeep"])
    @pytest.mark.asyncio
    async def test_mid_workflow_reply_offers_no_next_step(self, tool_name):
        from tools.consensus import ConsensusTool

        arguments = {"step": "look", "step_number": 1, "total_steps": 3, "next_step_required": True, "findings": "f"}
        arguments["model"] = "flash"
        if tool_name == "consensus":
            arguments["models"] = [{"model": "flash", "stance": stance} for stance in ("for", "against", "neutral")]
        consulted = {"model": "flash", "status": "success", "verdict": "v", "metadata": {"provider": "google"}}

        with (
            patch.object(cm, "MAX_CONVERSATION_TURNS", 1),
            patch.object(ConsensusTool, "_consult_model", return_value=consulted),
        ):
            result = await server._dispatch_tool_call(tool_name, arguments)
        payload = json.loads(result[0].text)

        note = payload["thread_full"]
        assert "This step could not be saved because the thread is full" in note
        assert "Run the workflow again in a new conversation, started without a continuation_id." in note
        assert payload["next_steps"] == note
        assert payload["next_step_required"] is False
        assert "continuation_id" not in payload
        assert not [key for key in payload if key.endswith("_required") and key != "next_step_required"]
        assert "required_actions" not in payload


@pytest.mark.parametrize("tool_name", ["planner", "tracer"])
@pytest.mark.asyncio
async def test_unsaved_final_step_does_not_point_at_a_continuation_id(tool_name):
    arguments = {"step": "look", "step_number": 1, "total_steps": 1, "next_step_required": False}
    if tool_name == "tracer":
        arguments.update(findings="f", target_description="t", trace_mode="precision", model="flash")

    with patch.object(cm, "MAX_CONVERSATION_TURNS", 1):
        result = await server._dispatch_tool_call(tool_name, arguments)
    payload = json.loads(result[0].text)

    assert payload["thread_full"]
    assert "continuation_id" not in payload["next_steps"]
    assert "Present the" in payload["next_steps"]
    assert "continuation" not in payload["output"]["presentation_guidelines"]


class TestSimpleToolTurnCap:
    async def _chat(self, thread_id: str, tmp_path) -> dict:
        context = ModelContext("flash")
        context._provider = create_mock_provider(model_name="flash")
        tool = ChatTool()
        arguments = {
            "prompt": "again",
            "continuation_id": thread_id,
            "model": "flash",
            "working_directory_absolute_path": str(tmp_path),
            "_model_context": context,
        }
        with patch.object(tool, "get_validated_temperature", return_value=(0.5, [])):
            result = await tool.execute(arguments)
        return json.loads(result[0].text)

    @pytest.mark.asyncio
    async def test_full_thread_answers_without_a_continuation_offer(self, tmp_path):
        with patch.object(cm, "MAX_CONVERSATION_TURNS", 2):
            payload = await self._chat(_full_thread("chat", 2), tmp_path)
            note = thread_full_note()

        assert payload["status"] == "success"
        assert not payload.get("continuation_offer")
        assert payload["content"].startswith("Test response")
        assert payload["content"].rstrip().endswith(note)

    @pytest.mark.asyncio
    async def test_new_thread_that_fills_on_its_first_reply_makes_no_offer(self, tmp_path):
        """With a one-turn cap the user turn fills the new thread before the reply is saved."""
        context = ModelContext("flash")
        context._provider = create_mock_provider(model_name="flash")
        tool = ChatTool()
        arguments = {
            "prompt": "hello",
            "model": "flash",
            "working_directory_absolute_path": str(tmp_path),
            "_model_context": context,
        }
        with (
            patch.object(cm, "MAX_CONVERSATION_TURNS", 1),
            patch.object(tool, "get_validated_temperature", return_value=(0.5, [])),
        ):
            result = await tool.execute(arguments)
            note = thread_full_note()
        payload = json.loads(result[0].text)

        assert payload["status"] == "success"
        assert not payload.get("continuation_offer")
        assert payload["content"].rstrip().endswith(note)

    @pytest.mark.asyncio
    async def test_thread_below_the_cap_keeps_offering_a_continuation(self, tmp_path):
        thread_id = _full_thread("chat", 2)

        payload = await self._chat(thread_id, tmp_path)

        assert payload["status"] == "continuation_available"
        assert payload["continuation_offer"]["continuation_id"] == thread_id
        assert thread_full_note() not in payload["content"]


@pytest.mark.asyncio
async def test_unsaved_docgen_step_with_files_left_does_not_ask_for_the_next_one():
    """Docgen forces continuation itself while files remain, whatever next_step_required said."""
    arguments = {
        "step": "document",
        "step_number": 1,
        "total_steps": 2,
        "next_step_required": False,
        "findings": "f",
        "num_files_documented": 1,
        "total_files_to_document": 2,
        "model": "flash",
    }

    with patch.object(cm, "MAX_CONVERSATION_TURNS", 1):
        result = await server._dispatch_tool_call("docgen", arguments)
    payload = json.loads(result[0].text)

    assert payload["next_steps"] == payload["thread_full"]
    assert "Run the workflow again in a new conversation" in payload["thread_full"]
    assert payload["next_step_required"] is False


@pytest.mark.asyncio
async def test_unsaved_step_keeps_an_expert_next_steps_list():
    from tools.debug import DebugIssueTool

    paused = {"status": "investigation_paused", "next_steps": ["Collect logs"]}
    arguments = {
        "step": "look",
        "step_number": 1,
        "total_steps": 2,
        "next_step_required": True,
        "findings": "f",
        "relevant_files": [__file__],
        "model": "flash",
    }

    with (
        patch.object(cm, "MAX_CONVERSATION_TURNS", 3),
        patch.object(DebugIssueTool, "_call_expert_analysis", return_value=paused),
    ):
        first = json.loads((await server._dispatch_tool_call("debug", dict(arguments)))[0].text)
        second = {
            **arguments,
            "step_number": 2,
            "next_step_required": False,
            "continuation_id": first["continuation_id"],
        }
        payload = json.loads((await server._dispatch_tool_call("debug", second))[0].text)

    assert payload["thread_full"]
    assert payload["next_steps"] == ["Collect logs"]


@pytest.mark.parametrize("advice", ["Compare the continuation_id across both logs.", "continuation_id " * 4])
def test_unsaved_final_step_leaves_an_expert_next_steps_string_alone(advice):
    tool = ThinkDeepTool()
    request = tool.get_workflow_request_model()(
        step="look", step_number=1, total_steps=1, next_step_required=False, findings="f"
    )
    response_data = {"status": "investigation_paused", "next_steps": advice}

    with patch.object(cm, "MAX_CONVERSATION_TURNS", 2):
        tool.store_conversation_turn(_full_thread("thinkdeep", 2), response_data, request)

    assert response_data["thread_full"]
    assert response_data["next_steps"] == advice
