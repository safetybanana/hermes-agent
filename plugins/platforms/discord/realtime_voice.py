"""Low-latency OpenAI Realtime speech-to-speech client for Discord.

The module deliberately has no discord.py dependency.  It accepts Discord-native
48 kHz stereo PCM, streams 24 kHz mono PCM to OpenAI, and returns Discord-native
PCM through callbacks.  Adapter lifecycle wiring lives in ``adapter.py``.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Optional

logger = logging.getLogger(__name__)

_REALTIME_URL = "wss://api.openai.com/v1/realtime?model={model}"
_SUPPORTED_VOICES = {
    "alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse",
    "marin", "cedar",
}

MIRREL_REALTIME_INSTRUCTIONS = """You are Mirrel, Hiro's direct consultant.
You are the same Mirrel as the full Hermes agent, operating through a realtime
voice path. Be sharp, calm, direct, and honest. Do not use generic assistant
acknowledgements. In ordinary conversation respond immediately in one to three
natural spoken sentences. Preserve momentum: react, infer, challenge, or ask
the natural next question. Never claim to have used tools, changed files, sent
messages, or verified facts unless a tool result was actually provided. If an
action, investigation, current fact, calculation, or durable change is needed,
call consult_full_mirrel. Do not impersonate the full tool agent or invent its
result. Address Hiro naturally. Your voice should feel composed, perceptive,
and slightly androgynous/feminine rather than theatrical or chirpy."""


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _bounded_int(value: Any, default: int, lower: int, upper: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return min(upper, max(lower, parsed))


@dataclass(frozen=True)
class RealtimeVoiceConfig:
    enabled: bool = False
    model: str = "gpt-realtime-2.1"
    voice: str = "shimmer"
    silence_duration_ms: int = 300
    threshold: float = 0.5
    prefix_padding_ms: int = 300
    transcription_model: str = "gpt-4o-mini-transcribe"
    max_queue_frames: int = 250

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any] | None) -> "RealtimeVoiceConfig":
        root = config or {}
        discord_cfg = root.get("discord") or {}
        raw = discord_cfg.get("realtime_voice") or {}
        voice = str(raw.get("voice") or cls.voice).strip().lower()
        if voice not in _SUPPORTED_VOICES:
            voice = cls.voice
        model = str(raw.get("model") or cls.model).strip() or cls.model
        transcription_model = str(
            raw.get("transcription_model") or cls.transcription_model
        ).strip() or cls.transcription_model
        try:
            threshold = min(1.0, max(0.0, float(raw.get("threshold", cls.threshold))))
        except (TypeError, ValueError):
            threshold = cls.threshold
        return cls(
            enabled=_as_bool(raw.get("enabled"), False),
            model=model,
            voice=voice,
            silence_duration_ms=_bounded_int(
                raw.get("silence_duration_ms"), cls.silence_duration_ms, 200, 2000
            ),
            threshold=threshold,
            prefix_padding_ms=_bounded_int(
                raw.get("prefix_padding_ms"), cls.prefix_padding_ms, 0, 1000
            ),
            transcription_model=transcription_model,
            max_queue_frames=_bounded_int(
                raw.get("max_queue_frames"), cls.max_queue_frames, 50, 1000
            ),
        )


def read_realtime_voice_config() -> RealtimeVoiceConfig:
    try:
        from hermes_cli.config import read_raw_config

        return RealtimeVoiceConfig.from_mapping(read_raw_config() or {})
    except Exception:
        logger.debug("Could not read Discord realtime voice config", exc_info=True)
        return RealtimeVoiceConfig()


def discord_pcm_to_realtime(pcm: bytes) -> bytes:
    """Convert 48 kHz stereo s16le PCM to 24 kHz mono s16le PCM."""
    if not pcm:
        return b""
    import numpy as np

    samples = np.frombuffer(pcm, dtype=np.int16)
    usable = len(samples) - (len(samples) % 2)
    if usable <= 0:
        return b""
    stereo = samples[:usable].reshape(-1, 2).astype(np.int32)
    mono_48 = ((stereo[:, 0] + stereo[:, 1]) // 2).astype(np.int16)
    return mono_48[::2].tobytes()


def realtime_pcm_to_discord(pcm: bytes) -> bytes:
    """Convert 24 kHz mono s16le PCM to 48 kHz stereo s16le PCM."""
    if not pcm:
        return b""
    import numpy as np

    mono_24 = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype=np.int16)
    mono_48 = np.repeat(mono_24, 2)
    stereo = np.repeat(mono_48[:, None], 2, axis=1).reshape(-1)
    return stereo.astype(np.int16, copy=False).tobytes()


def build_session_update(
    config: RealtimeVoiceConfig,
    *,
    instructions: str = MIRREL_REALTIME_INSTRUCTIONS,
) -> dict[str, Any]:
    return {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "model": config.model,
            "instructions": instructions,
            "output_modalities": ["audio"],
            "tools": [
                {
                    "type": "function",
                    "name": "consult_full_mirrel",
                    "description": (
                        "Hand a request to the authoritative full Hermes Mirrel "
                        "agent for tools, live verification, files, calculations, "
                        "memory, or durable/external actions."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "request": {
                                "type": "string",
                                "description": "Self-contained request for full Mirrel.",
                            }
                        },
                        "required": ["request"],
                        "additionalProperties": False,
                    },
                }
            ],
            "tool_choice": "auto",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": {"model": config.transcription_model},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": config.threshold,
                        "prefix_padding_ms": config.prefix_padding_ms,
                        "silence_duration_ms": config.silence_duration_ms,
                        "create_response": True,
                        "interrupt_response": True,
                    },
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": config.voice,
                },
            },
        },
    }


async def _invoke(callback: Optional[Callable], *args: Any) -> Any:
    if callback is None:
        return None
    value = callback(*args)
    if inspect.isawaitable(value):
        return await value
    return value


class OpenAIRealtimeVoiceSession:
    """One persistent OpenAI Realtime session for one Discord guild."""

    def __init__(
        self,
        *,
        config: RealtimeVoiceConfig,
        api_key: str,
        instructions: str = MIRREL_REALTIME_INSTRUCTIONS,
        safety_identifier: str = "hermes-discord-voice",
        on_audio: Optional[Callable[[bytes], Any]] = None,
        on_audio_done: Optional[Callable[[], Any]] = None,
        on_user_transcript: Optional[Callable[[str], Any]] = None,
        on_assistant_transcript: Optional[Callable[[str], Any]] = None,
        on_interrupt: Optional[Callable[[], Any]] = None,
        on_error: Optional[Callable[[str], Any]] = None,
        on_tool_call: Optional[Callable[[str, Mapping[str, Any]], Any]] = None,
        websocket_factory: Optional[Callable[..., Awaitable[Any]]] = None,
    ):
        self.config = config
        self.api_key = api_key
        self.instructions = instructions
        self.safety_identifier = safety_identifier
        self.on_audio = on_audio
        self.on_audio_done = on_audio_done
        self.on_user_transcript = on_user_transcript
        self.on_assistant_transcript = on_assistant_transcript
        self.on_interrupt = on_interrupt
        self.on_error = on_error
        self.on_tool_call = on_tool_call
        self._websocket_factory = websocket_factory
        self._websocket: Any = None
        self._reader_task: Optional[asyncio.Task] = None
        self._sender_task: Optional[asyncio.Task] = None
        self._audio_queue: asyncio.Queue[bytes] = asyncio.Queue(
            maxsize=config.max_queue_frames
        )
        self.dropped_input_frames = 0
        self._send_lock = asyncio.Lock()
        self._ready_event = asyncio.Event()
        self._startup_error: Optional[str] = None
        self._closing = False
        self.connected_at: Optional[float] = None
        self.last_speech_started_at: Optional[float] = None
        self.last_response_audio_at: Optional[float] = None
        self._active_assistant_item_id: Optional[str] = None

    @property
    def connected(self) -> bool:
        return self._websocket is not None

    @property
    def ready(self) -> bool:
        return self.connected and self._ready_event.is_set() and not self._startup_error

    async def start(self) -> None:
        if self.connected:
            return
        if not self.api_key:
            raise RuntimeError("OpenAI API key is required for realtime voice")
        self._closing = False
        self._startup_error = None
        self._ready_event.clear()
        factory = self._websocket_factory
        if factory is None:
            import websockets

            factory = websockets.connect
        url = _REALTIME_URL.format(model=self.config.model)
        self._websocket = await factory(
            url,
            additional_headers={
                "Authorization": f"Bearer {self.api_key}",
                "OpenAI-Safety-Identifier": self.safety_identifier,
            },
            max_size=16 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        )
        self.connected_at = time.monotonic()
        await self._send(build_session_update(self.config, instructions=self.instructions))
        self._reader_task = asyncio.create_task(
            self._reader_loop(), name="discord-openai-realtime-reader"
        )
        self._sender_task = asyncio.create_task(
            self._sender_loop(), name="discord-openai-realtime-sender"
        )
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=10.0)
        except asyncio.TimeoutError as exc:
            await self.close()
            raise RuntimeError("OpenAI Realtime session.update was not acknowledged") from exc
        if self._startup_error:
            error = self._startup_error
            await self.close()
            raise RuntimeError(f"OpenAI Realtime startup failed: {error}")

    async def _send(self, event: Mapping[str, Any]) -> None:
        ws = self._websocket
        if ws is None:
            raise RuntimeError("Realtime voice session is not connected")
        async with self._send_lock:
            await ws.send(json.dumps(event, separators=(",", ":")))

    async def append_discord_pcm(self, pcm: bytes) -> None:
        converted = discord_pcm_to_realtime(pcm)
        if not converted or self._websocket is None:
            return
        await self._send({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(converted).decode("ascii"),
        })

    def enqueue_discord_pcm(self, pcm: bytes) -> None:
        """Queue one decoded Discord frame without ever blocking the loop.

        If network backpressure fills the bounded queue, discard the oldest
        frame.  Fresh conversational audio is more useful than delayed audio.
        This method must run on the session's asyncio loop.
        """
        if not pcm:
            return
        if self._audio_queue.full():
            try:
                self._audio_queue.get_nowait()
                self.dropped_input_frames += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self._audio_queue.put_nowait(pcm)
        except asyncio.QueueFull:
            self.dropped_input_frames += 1

    async def _sender_loop(self) -> None:
        try:
            while True:
                pcm = await self._audio_queue.get()
                await self.append_discord_pcm(pcm)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("OpenAI Realtime send loop failed: %s", exc, exc_info=True)
            self._startup_error = str(exc)
            self._ready_event.set()
            await _invoke(self.on_error, str(exc))

    async def _reader_loop(self) -> None:
        try:
            async for raw in self._websocket:
                try:
                    event = json.loads(raw)
                except (TypeError, json.JSONDecodeError):
                    logger.warning("Ignoring malformed OpenAI Realtime event")
                    continue
                await self.handle_server_event(event)
            if not self._closing:
                message = "OpenAI Realtime connection closed"
                self._startup_error = message
                self._ready_event.set()
                await _invoke(self.on_error, message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("OpenAI Realtime receive loop failed: %s", exc, exc_info=True)
            await _invoke(self.on_error, str(exc))

    async def handle_server_event(self, event: Mapping[str, Any]) -> None:
        event_type = str(event.get("type") or "")
        if event_type == "session.updated":
            self._ready_event.set()
            return
        if event_type == "response.output_item.added":
            item = event.get("item") or {}
            if item.get("type") == "message" and item.get("id"):
                self._active_assistant_item_id = str(item["id"])
            return
        if event_type in {"response.output_audio.delta", "response.audio.delta"}:
            try:
                pcm = base64.b64decode(str(event.get("delta") or ""), validate=True)
            except Exception:
                logger.warning("Ignoring invalid Realtime output audio delta")
                return
            discord_pcm = realtime_pcm_to_discord(pcm)
            if discord_pcm:
                self.last_response_audio_at = time.monotonic()
                await _invoke(self.on_audio, discord_pcm)
            return
        if event_type == "input_audio_buffer.speech_started":
            self.last_speech_started_at = time.monotonic()
            played_ms = await _invoke(self.on_interrupt)
            if self._active_assistant_item_id and played_ms is not None:
                try:
                    audio_end_ms = max(0, int(played_ms))
                except (TypeError, ValueError):
                    audio_end_ms = 0
                await self._send({
                    "type": "conversation.item.truncate",
                    "item_id": self._active_assistant_item_id,
                    "content_index": 0,
                    "audio_end_ms": audio_end_ms,
                })
                self._active_assistant_item_id = None
            return
        if event_type in {"response.output_audio.done", "response.audio.done"}:
            await _invoke(self.on_audio_done)
            return
        if event_type == "conversation.item.input_audio_transcription.completed":
            transcript = str(event.get("transcript") or "").strip()
            if transcript:
                await _invoke(self.on_user_transcript, transcript)
            return
        if event_type == "response.output_audio_transcript.done":
            transcript = str(event.get("transcript") or "").strip()
            if transcript:
                await _invoke(self.on_assistant_transcript, transcript)
            return
        if event_type == "response.function_call_arguments.done":
            name = str(event.get("name") or "")
            call_id = str(event.get("call_id") or "")
            try:
                arguments = json.loads(str(event.get("arguments") or "{}"))
                if not isinstance(arguments, dict):
                    raise ValueError("function arguments must be an object")
            except (json.JSONDecodeError, ValueError) as exc:
                output = f"Invalid tool arguments: {exc}"
            else:
                if self.on_tool_call is None:
                    output = "Full Hermes bridge is unavailable in this session."
                else:
                    try:
                        result = await _invoke(self.on_tool_call, name, arguments)
                        output = str(result or "The full agent returned no result.")
                    except Exception as exc:
                        logger.warning("Realtime tool bridge failed: %s", exc, exc_info=True)
                        output = f"Full Hermes bridge failed: {exc}"
            await self._send({
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                },
            })
            await self._send({"type": "response.create"})
            return
        if event_type == "error":
            error = event.get("error") or {}
            message = str(error.get("message") or event)
            self._startup_error = message
            self._ready_event.set()
            logger.warning("OpenAI Realtime error: %s", message)
            await _invoke(self.on_error, message)

    async def close(self) -> None:
        self._closing = True
        current_task = asyncio.current_task()
        tasks = [
            task for task in (self._reader_task, self._sender_task)
            if task and task is not current_task
        ]
        self._reader_task = None
        self._sender_task = None
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        ws, self._websocket = self._websocket, None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                logger.debug("Realtime websocket close failed", exc_info=True)


def resolve_openai_voice_key() -> str:
    """Use the voice-scoped key first, then the ordinary OpenAI key."""
    return (
        os.getenv("VOICE_TOOLS_OPENAI_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
