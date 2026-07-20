"""Tests for the Realtime voice handoff into the authoritative gateway turn."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.mark.asyncio
async def test_agent_wrapper_forwards_realtime_handoff_state():
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    runner = object.__new__(GatewayRunner)
    runner.config = SimpleNamespace(multiplex_profiles=False)
    runner._run_agent_inner = AsyncMock(return_value={"final_response": "ok"})
    source = SessionSource(
        platform=Platform.DISCORD,
        chat_id="1515605665479917680",
        user_id="1234",
        user_name="Hiro",
        chat_type="channel",
    )

    result = await runner._run_agent(
        message="Check the live gateway state.",
        context_prompt="",
        history=[],
        source=source,
        session_id="session-1",
        realtime_handoff=True,
    )

    assert result == {"final_response": "ok"}
    assert runner._run_agent_inner.await_args.kwargs["realtime_handoff"] is True


@pytest.mark.asyncio
async def test_realtime_tool_handoff_reuses_voice_source_and_marks_turn_silent():
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    source = SessionSource(
        platform=Platform.DISCORD,
        chat_id="1515605665479917680",
        user_id="1234",
        user_name="Hiro",
        chat_type="channel",
    )
    adapter = SimpleNamespace(_voice_sources={77: source.to_dict()})

    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner._is_user_authorized = MagicMock(return_value=True)
    runner._handle_message = AsyncMock(return_value="Verified full-agent result")

    result = await runner._handle_realtime_tool_call(
        guild_id=77,
        request="Check the live gateway state.",
    )

    assert result == "Verified full-agent result"
    event = runner._handle_message.await_args.args[0]
    assert event.text == "Check the live gateway state."
    assert event.source.chat_id == source.chat_id
    assert event.source.user_id == source.user_id
    assert event.metadata["realtime_handoff"] is True
    assert event.internal is False

    runner._voice_mode = {runner._voice_key(source.platform, source.chat_id): "all"}
    assert runner._should_send_voice_reply(event, "No duplicate", []) is False


@pytest.mark.asyncio
async def test_realtime_tool_handoff_fails_closed_without_bound_source():
    from gateway.config import Platform
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.DISCORD: SimpleNamespace(_voice_sources={})}
    runner._handle_message = AsyncMock()

    result = await runner._handle_realtime_tool_call(guild_id=77, request="Do it")

    assert "not bound" in result.lower()
    runner._handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_final_realtime_transcript_is_persisted_in_bound_session():
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    source = SessionSource(
        platform=Platform.DISCORD,
        chat_id="1515605665479917680",
        user_id="1234",
        user_name="Hiro",
        chat_type="channel",
    )
    adapter = SimpleNamespace(_voice_sources={77: source.to_dict()})
    backing_store = object()
    store = SimpleNamespace(
        _store=backing_store,
        get_or_create_session=AsyncMock(
            return_value=SimpleNamespace(session_id="session-1")
        ),
        append_to_transcript=AsyncMock(),
    )
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner.session_store = backing_store
    runner._async_session_store = store
    runner._is_user_authorized = MagicMock(return_value=True)

    await runner._handle_realtime_transcript(
        guild_id=77, role="assistant", transcript="A concise live reply."
    )

    store.get_or_create_session.assert_awaited_once()
    store.append_to_transcript.assert_awaited_once_with(
        "session-1",
        {"role": "assistant", "content": "A concise live reply."},
    )
