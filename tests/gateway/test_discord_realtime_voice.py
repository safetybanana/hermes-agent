"""Unit tests for the Discord OpenAI Realtime voice sidecar."""

import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture
def config_mapping():
    return {
        "discord": {
            "realtime_voice": {
                "enabled": True,
                "model": "gpt-realtime-2.1",
                "voice": "shimmer",
                "silence_duration_ms": 300,
            }
        }
    }


def test_realtime_config_is_securely_disabled_by_default():
    from plugins.platforms.discord.realtime_voice import RealtimeVoiceConfig

    cfg = RealtimeVoiceConfig.from_mapping({})

    assert cfg.enabled is False
    assert cfg.model == "gpt-realtime-2.1"
    assert cfg.voice == "shimmer"


def test_realtime_config_reads_and_clamps_values(config_mapping):
    from plugins.platforms.discord.realtime_voice import RealtimeVoiceConfig

    cfg = RealtimeVoiceConfig.from_mapping(config_mapping)
    assert cfg.enabled is True
    assert cfg.silence_duration_ms == 300

    config_mapping["discord"]["realtime_voice"]["silence_duration_ms"] = 1
    assert RealtimeVoiceConfig.from_mapping(config_mapping).silence_duration_ms == 200


def test_discord_pcm_converts_to_realtime_pcm_and_back():
    np = pytest.importorskip("numpy")
    from plugins.platforms.discord.realtime_voice import (
        discord_pcm_to_realtime,
        realtime_pcm_to_discord,
    )

    # One Discord 20 ms frame: 960 stereo samples at 48 kHz.
    mono_48k = np.arange(960, dtype=np.int16)
    stereo_48k = np.repeat(mono_48k[:, None], 2, axis=1).reshape(-1).tobytes()

    mono_24k = discord_pcm_to_realtime(stereo_48k)
    assert len(mono_24k) == 960  # 480 mono samples * 2 bytes

    round_trip = realtime_pcm_to_discord(mono_24k)
    assert len(round_trip) == 3840
    decoded = np.frombuffer(round_trip, dtype=np.int16).reshape(-1, 2)
    assert np.array_equal(decoded[:, 0], decoded[:, 1])


def test_session_update_requests_audio_vad_and_transcription(config_mapping):
    from plugins.platforms.discord.realtime_voice import (
        RealtimeVoiceConfig,
        build_session_update,
    )

    event = build_session_update(
        RealtimeVoiceConfig.from_mapping(config_mapping),
        instructions="You are Mirrel.",
    )

    assert event["type"] == "session.update"
    session = event["session"]
    assert session["output_modalities"] == ["audio"]
    assert session["audio"]["input"]["format"]["rate"] == 24000
    assert session["audio"]["input"]["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.5,
        "prefix_padding_ms": 300,
        "silence_duration_ms": 300,
        "create_response": True,
        "interrupt_response": True,
    }
    assert session["audio"]["input"]["transcription"]["model"] == "gpt-4o-mini-transcribe"
    assert session["audio"]["output"]["voice"] == "shimmer"
    assert session["audio"]["output"]["format"] == {
        "type": "audio/pcm", "rate": 24000
    }
    assert session["tools"][0]["name"] == "consult_full_mirrel"
    assert session["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_client_appends_audio_and_routes_server_events(config_mapping):
    from plugins.platforms.discord.realtime_voice import (
        OpenAIRealtimeVoiceSession,
        RealtimeVoiceConfig,
    )

    websocket = AsyncMock()
    audio_chunks = []
    transcripts = []
    interrupted = AsyncMock(return_value=20)
    audio_done = AsyncMock()
    tool_call = AsyncMock(return_value="The full agent verified it.")
    session = OpenAIRealtimeVoiceSession(
        config=RealtimeVoiceConfig.from_mapping(config_mapping),
        api_key="secret",
        instructions="You are Mirrel.",
        on_audio=audio_chunks.append,
        on_user_transcript=transcripts.append,
        on_interrupt=interrupted,
        on_audio_done=audio_done,
        on_tool_call=tool_call,
        websocket_factory=AsyncMock(return_value=websocket),
    )
    session._websocket = websocket

    await session.append_discord_pcm(b"\x00" * 3840)
    sent = json.loads(websocket.send.await_args.args[0])
    assert sent["type"] == "input_audio_buffer.append"
    assert len(base64.b64decode(sent["audio"])) == 960

    payload = base64.b64encode(b"\x01\x00" * 480).decode()
    await session.handle_server_event({"type": "response.output_audio.delta", "delta": payload})
    assert len(audio_chunks[0]) == 3840

    await session.handle_server_event({
        "type": "response.output_item.added",
        "item": {"id": "assistant_item_1", "type": "message"},
    })
    websocket.send.reset_mock()
    await session.handle_server_event({"type": "input_audio_buffer.speech_started"})
    interrupted.assert_awaited_once()
    truncate = json.loads(websocket.send.await_args.args[0])
    assert truncate == {
        "type": "conversation.item.truncate",
        "item_id": "assistant_item_1",
        "content_index": 0,
        "audio_end_ms": 20,
    }

    await session.handle_server_event({"type": "response.output_audio.done"})
    audio_done.assert_awaited_once()

    await session.handle_server_event({
        "type": "conversation.item.input_audio_transcription.completed",
        "transcript": "Hello Mirrel",
    })
    assert transcripts == ["Hello Mirrel"]

    websocket.send.reset_mock()
    await session.handle_server_event({
        "type": "response.function_call_arguments.done",
        "name": "consult_full_mirrel",
        "call_id": "call_1",
        "arguments": json.dumps({"request": "Check the live gateway"}),
    })
    tool_call.assert_awaited_once_with(
        "consult_full_mirrel", {"request": "Check the live gateway"}
    )
    sent_events = [json.loads(call.args[0]) for call in websocket.send.await_args_list]
    assert sent_events[0] == {
        "type": "conversation.item.create",
        "item": {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "The full agent verified it.",
        },
    }
    assert sent_events[1] == {"type": "response.create"}


@pytest.mark.asyncio
async def test_start_waits_for_session_updated_readiness(config_mapping):
    from plugins.platforms.discord.realtime_voice import (
        OpenAIRealtimeVoiceSession,
        RealtimeVoiceConfig,
    )

    class FakeWebSocket:
        def __init__(self):
            self.sent = []
            self._events = iter([
                json.dumps({"type": "session.created"}),
                json.dumps({"type": "session.updated"}),
            ])
            self.closed = False

        async def send(self, payload):
            self.sent.append(json.loads(payload))

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._events)
            except StopIteration:
                await asyncio.Future()

        async def close(self):
            self.closed = True

    websocket = FakeWebSocket()
    session = OpenAIRealtimeVoiceSession(
        config=RealtimeVoiceConfig.from_mapping(config_mapping),
        api_key="secret",
        websocket_factory=AsyncMock(return_value=websocket),
    )

    await session.start()
    assert session.ready is True
    assert websocket.sent[0]["type"] == "session.update"
    await session.close()
    assert websocket.closed is True


@pytest.mark.asyncio
async def test_clean_websocket_eof_during_startup_fails_closed(config_mapping):
    from plugins.platforms.discord.realtime_voice import (
        OpenAIRealtimeVoiceSession,
        RealtimeVoiceConfig,
    )

    class ClosingWebSocket:
        def __init__(self):
            self.events = iter([json.dumps({"type": "session.updated"})])

        async def send(self, _payload):
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.events)
            except StopIteration:
                raise StopAsyncIteration

        async def close(self):
            return None

    errors = AsyncMock()
    session = OpenAIRealtimeVoiceSession(
        config=RealtimeVoiceConfig.from_mapping(config_mapping),
        api_key="secret",
        websocket_factory=AsyncMock(return_value=ClosingWebSocket()),
        on_error=errors,
    )

    with pytest.raises(RuntimeError, match="connection closed"):
        await session.start()
    errors.assert_awaited()


def test_audio_queue_drops_stale_frame_instead_of_growing_unbounded(config_mapping):
    from plugins.platforms.discord.realtime_voice import (
        OpenAIRealtimeVoiceSession,
        RealtimeVoiceConfig,
    )

    config_mapping["discord"]["realtime_voice"]["max_queue_frames"] = 50
    session = OpenAIRealtimeVoiceSession(
        config=RealtimeVoiceConfig.from_mapping(config_mapping),
        api_key="secret",
    )
    # Replace with a one-frame queue to make overflow deterministic.
    import asyncio
    session._audio_queue = asyncio.Queue(maxsize=1)

    session.enqueue_discord_pcm(b"old")
    session.enqueue_discord_pcm(b"new")

    assert session._audio_queue.get_nowait() == b"new"
    assert session.dropped_input_frames == 1


def _bare_adapter(realtime_config):
    from gateway.config import Platform, PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    adapter = object.__new__(DiscordAdapter)
    adapter.platform = Platform.DISCORD
    adapter.config = PlatformConfig(enabled=True, extra={})
    adapter._realtime_voice_cfg = realtime_config
    adapter._realtime_voice_sessions = {}
    adapter._realtime_voice_loops = {}
    adapter._realtime_voice_user_ids = {}
    adapter._voice_mixers = {}
    adapter._voice_text_channels = {}
    adapter._voice_clients = {}
    adapter._realtime_transcript_callback = None
    adapter._realtime_tool_callback = None
    return adapter


@pytest.mark.asyncio
async def test_adapter_starts_routes_and_stops_realtime_session(config_mapping):
    from plugins.platforms.discord.realtime_voice import RealtimeVoiceConfig

    adapter = _bare_adapter(RealtimeVoiceConfig.from_mapping(config_mapping))
    mixer = MagicMock()
    mixer.append_speech_stream = MagicMock()
    mixer.finish_speech_stream = MagicMock()
    mixer.speech_stream_played_ms.return_value = 20
    mixer.stop_speech = MagicMock()
    adapter._voice_mixers[123] = mixer

    fake_session = AsyncMock()
    fake_session.enqueue_discord_pcm = MagicMock()
    factory = MagicMock(return_value=fake_session)
    adapter._realtime_session_factory = factory
    adapter._realtime_tool_callback = AsyncMock(return_value="verified")

    with patch(
        "plugins.platforms.discord.realtime_voice.resolve_openai_voice_key",
        return_value="secret",
    ):
        assert await adapter._start_realtime_voice(123) is True

    fake_session.start.assert_awaited_once()
    kwargs = factory.call_args.kwargs
    kwargs["on_audio"](b"pcm")
    kwargs["on_audio_done"]()
    await kwargs["on_interrupt"]()
    assert await kwargs["on_tool_call"](
        "consult_full_mirrel", {"request": "Check it"}
    ) == "verified"
    mixer.append_speech_stream.assert_called_once_with(b"pcm")
    mixer.finish_speech_stream.assert_called_once()
    mixer.stop_speech.assert_called_once()
    adapter._realtime_tool_callback.assert_awaited_once_with(
        guild_id=123, request="Check it"
    )

    await kwargs["on_error"]("socket died")
    await asyncio.sleep(0)
    assert 123 not in adapter._realtime_voice_sessions
    fake_session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_join_wires_realtime_before_receiver_starts(config_mapping):
    from plugins.platforms.discord.realtime_voice import RealtimeVoiceConfig

    adapter = _bare_adapter(RealtimeVoiceConfig.from_mapping(config_mapping))
    from unittest.mock import MagicMock, AsyncMock, patch
    import asyncio

    adapter._client = MagicMock()
    adapter._voice_locks = {}
    adapter._voice_timeout_tasks = {}
    adapter._voice_receivers = {}
    adapter._voice_listen_tasks = {}
    adapter._allowed_user_ids = {"42"}
    adapter._voice_fx_cfg = {"enabled": False}
    adapter._reset_voice_timeout = MagicMock()
    adapter._install_voice_mixer = AsyncMock()
    adapter._start_realtime_voice = AsyncMock(return_value=True)
    realtime_callback = MagicMock()
    adapter._make_realtime_pcm_callback = MagicMock(return_value=realtime_callback)

    channel = MagicMock()
    channel.guild.id = 123
    vc = MagicMock()
    vc.is_connected.return_value = True
    channel.connect = AsyncMock(return_value=vc)
    receiver = MagicMock()

    with patch(
        "plugins.platforms.discord.adapter.VoiceReceiver",
        return_value=receiver,
    ) as receiver_cls:
        assert await adapter.join_voice_channel(channel) is True

    adapter._install_voice_mixer.assert_awaited_once_with(123, vc)
    adapter._start_realtime_voice.assert_awaited_once_with(123)
    receiver_cls.assert_called_once_with(
        vc,
        allowed_user_ids={"42"},
        pcm_frame_callback=realtime_callback,
    )
    receiver.start.assert_called_once()

    task = adapter._voice_listen_tasks.pop(123)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


@pytest.mark.asyncio
async def test_buffered_stt_path_is_suppressed_while_realtime_is_active(config_mapping):
    from plugins.platforms.discord.realtime_voice import RealtimeVoiceConfig
    from unittest.mock import patch

    adapter = _bare_adapter(RealtimeVoiceConfig.from_mapping(config_mapping))
    adapter._realtime_voice_sessions[123] = object()

    with patch(
        "plugins.platforms.discord.adapter.VoiceReceiver.pcm_to_wav"
    ) as convert:
        await adapter._process_voice_input(123, 42, b"pcm")

    convert.assert_not_called()


def test_pcm_callback_uploads_only_the_voice_join_owner(config_mapping):
    import asyncio
    from unittest.mock import MagicMock
    from plugins.platforms.discord.realtime_voice import RealtimeVoiceConfig

    adapter = _bare_adapter(RealtimeVoiceConfig.from_mapping(config_mapping))
    session = MagicMock()
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    loop.is_closed.return_value = False
    adapter._realtime_voice_sessions[123] = session
    adapter._realtime_voice_loops[123] = loop
    adapter._realtime_voice_user_ids[123] = "42"

    callback = adapter._make_realtime_pcm_callback(123)
    callback(99, b"unauthorized")
    callback(42, b"authorized")

    loop.call_soon_threadsafe.assert_called_once_with(
        session.enqueue_discord_pcm, b"authorized"
    )
