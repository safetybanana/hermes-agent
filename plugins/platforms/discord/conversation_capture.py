"""Private, temporary evidence for Discord Realtime conversations.

The store owns only newly-added local WAV/transcript artifacts. Discord messages,
Hermes session history, and durable memory are outside this lifecycle.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import re
import stat
import struct
import time
import uuid
from typing import Optional


_WAV_HEADER_BYTES = 44
_PCM_CHANNELS = 1
_PCM_SAMPLE_RATE = 24_000
_PCM_SAMPLE_WIDTH = 2
_PCM_FRAME_BYTES = _PCM_CHANNELS * _PCM_SAMPLE_WIDTH
_WRITE_QUEUE_MAX_EVENTS = 5_000
_WRITE_BATCH_DELAY_SECONDS = 0.02
_MAX_TRANSCRIPT_BYTES = 8 * 1024 * 1024
_MAX_METADATA_BYTES = 64 * 1024
_PRE_SPEECH_PCM_BYTES = 5 * _PCM_SAMPLE_RATE * _PCM_FRAME_BYTES
_MAX_PRACTICE_MARKERS = 128
_PRACTICE_MARKER_RE = re.compile(r"\bpractice\s+(start|finish|end)\b", re.IGNORECASE)
_STANDALONE_PRACTICE_MARKER_RE = re.compile(
    r"^\s*(?:(?:okay|ok|yeah|alright)\s*[,.:;-]?\s*)?practice\s+(start|finish|end)\s*[.!?]*\s*$",
    re.IGNORECASE,
)

logger = logging.getLogger(__name__)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short write")
        view = view[written:]


def _read_exact(fd: int, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _open_regular(path: Path, flags: int, mode: int = 0o600) -> int:
    fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), mode)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"not a regular file: {path.name}")
        return fd
    except Exception:
        os.close(fd)
        raise


def _wav_header(data_bytes: int) -> bytes:
    byte_rate = _PCM_SAMPLE_RATE * _PCM_CHANNELS * _PCM_SAMPLE_WIDTH
    block_align = _PCM_CHANNELS * _PCM_SAMPLE_WIDTH
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_bytes,
        b"WAVE",
        b"fmt ",
        16,
        1,
        _PCM_CHANNELS,
        _PCM_SAMPLE_RATE,
        byte_rate,
        block_align,
        _PCM_SAMPLE_WIDTH * 8,
        b"data",
        data_bytes,
    )


@dataclass
class _CaptureRecord:
    guild_id: str
    user_id: str
    token: str
    wav_path: Path
    transcript_path: Path
    metadata_path: Path
    created_at: float
    last_speech_at: Optional[float] = None
    data_bytes: int = 0
    practice_markers: list[dict[str, object]] = field(default_factory=list)


class DiscordConversationCaptureStore:
    """Adapter-owned capture state that survives voice session disconnects."""

    def __init__(
        self,
        *,
        root: Path,
        inactivity_seconds: float,
        max_bytes: int,
        capture_enabled: bool = True,
    ) -> None:
        self.root = Path(root)
        self.inactivity_seconds = float(inactivity_seconds)
        self.max_bytes = max(0, int(max_bytes))
        self.capture_enabled = bool(capture_enabled)
        self._records: dict[tuple[str, str], _CaptureRecord] = {}
        self._expiry_tasks: dict[tuple[str, str], asyncio.Task] = {}
        self._expiry_generations: dict[tuple[str, str], int] = {}
        self._pre_speech_pcm: dict[tuple[str, str], bytearray] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._write_queue: asyncio.Queue[tuple[str, str, str, object]] = (
            asyncio.Queue(maxsize=_WRITE_QUEUE_MAX_EVENTS)
        )
        self._writer_task: Optional[asyncio.Task] = None
        self.dropped_pcm_events = 0
        self.write_errors = 0
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._reject_symlinked_ancestors()
        try:
            root_status = self.root.lstat()
        except FileNotFoundError:
            if not self.capture_enabled:
                self._loop = asyncio.get_running_loop()
                self._started = True
                return
            self.root.mkdir(parents=True, exist_ok=False, mode=0o700)
            self._reject_symlinked_ancestors()
            root_status = self.root.lstat()
        root_mode = root_status.st_mode
        if stat.S_ISLNK(root_mode) or not stat.S_ISDIR(root_mode):
            raise RuntimeError("conversation evidence root must be a real directory")
        if hasattr(os, "getuid") and root_status.st_uid != os.getuid():
            raise RuntimeError("conversation evidence root must be user-owned")
        os.chmod(self.root, 0o700)
        self._loop = asyncio.get_running_loop()
        self._started = True
        self._load_existing_records()
        self._cleanup_unloaded_owned_entries()
        if self.capture_enabled:
            self._writer_task = self._loop.create_task(
                self._writer_loop(), name="discord-conversation-writer"
            )

    def _reject_symlinked_ancestors(self) -> None:
        current = self.root
        while True:
            try:
                mode = current.lstat().st_mode
            except FileNotFoundError:
                pass
            else:
                if stat.S_ISLNK(mode):
                    raise RuntimeError(
                        f"conversation evidence path has symlinked ancestor: {current}"
                    )
            if current.parent == current:
                break
            current = current.parent

    @staticmethod
    def _is_regular_private_file(path: Path) -> bool:
        try:
            status = path.lstat()
        except FileNotFoundError:
            return False
        mode = status.st_mode
        if not stat.S_ISREG(mode) or stat.S_ISLNK(mode):
            return False
        if hasattr(os, "getuid") and status.st_uid != os.getuid():
            raise RuntimeError(f"conversation evidence file is not user-owned: {path.name}")
        if stat.S_IMODE(mode) != 0o600:
            os.chmod(path, 0o600, follow_symlinks=False)
        return True

    def _load_existing_records(self) -> None:
        now = time.time()
        for metadata_path in self.root.glob("discord-conversation-*.json"):
            if not self._is_regular_private_file(metadata_path):
                continue
            try:
                if metadata_path.stat().st_size > _MAX_METADATA_BYTES:
                    continue
                payload = json.loads(metadata_path.read_text(encoding="utf-8"))
                token = str(payload["token"])
                expected_stem = f"discord-conversation-{token}"
                if (
                    len(token) != 32
                    or any(character not in "0123456789abcdef" for character in token)
                    or metadata_path.name != f"{expected_stem}.json"
                    or payload.get("wav") != f"{expected_stem}.wav"
                    or payload.get("transcript") != f"{expected_stem}.txt"
                    or payload.get("version") != 1
                ):
                    continue
                guild_id = str(payload["guild_id"])
                user_id = str(payload["user_id"])
                created_at = float(payload["created_at"])
                raw_last_speech = payload.get("last_speech_at")
                last_speech_at = (
                    None if raw_last_speech is None else float(raw_last_speech)
                )
                raw_markers = payload.get("practice_markers", [])
                if not isinstance(raw_markers, list) or len(raw_markers) > _MAX_PRACTICE_MARKERS:
                    continue
                practice_markers: list[dict[str, object]] = []
                for marker in raw_markers:
                    if not isinstance(marker, dict):
                        raise ValueError("invalid practice marker")
                    kind = marker.get("kind")
                    source = marker.get("source")
                    offset = marker.get("capture_offset_seconds")
                    standalone = marker.get("standalone", False)
                    if (
                        kind not in {"start", "finish"}
                        or source != "provider_final_transcript"
                        or not isinstance(offset, (int, float))
                        or not math.isfinite(float(offset))
                        or float(offset) < 0
                        or not isinstance(standalone, bool)
                    ):
                        raise ValueError("invalid practice marker")
                    practice_markers.append(
                        {
                            "kind": kind,
                            "source": source,
                            "capture_offset_seconds": float(offset),
                            "standalone": standalone,
                        }
                    )
                if (
                    not guild_id
                    or not user_id
                    or not math.isfinite(created_at)
                    or (
                        last_speech_at is not None
                        and not math.isfinite(last_speech_at)
                    )
                ):
                    continue
                wav_path = self.root / f"{expected_stem}.wav"
                transcript_path = self.root / f"{expected_stem}.txt"
                if not (
                    self._is_regular_private_file(wav_path)
                    and self._is_regular_private_file(transcript_path)
                ):
                    continue
                wav_size = wav_path.stat().st_size
                if wav_size < _WAV_HEADER_BYTES:
                    continue
                data_bytes = wav_size - _WAV_HEADER_BYTES
                if (
                    data_bytes > self.max_bytes
                    or data_bytes % _PCM_FRAME_BYTES != 0
                    or transcript_path.stat().st_size > _MAX_TRANSCRIPT_BYTES
                ):
                    continue
                wav_fd = _open_regular(wav_path, os.O_RDONLY)
                try:
                    wav_header = _read_exact(wav_fd, _WAV_HEADER_BYTES)
                finally:
                    os.close(wav_fd)
                if wav_header != _wav_header(data_bytes):
                    continue
            except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
                continue

            record = _CaptureRecord(
                guild_id=guild_id,
                user_id=user_id,
                token=token,
                wav_path=wav_path,
                transcript_path=transcript_path,
                metadata_path=metadata_path,
                created_at=created_at,
                last_speech_at=last_speech_at,
                data_bytes=data_bytes,
                practice_markers=practice_markers,
            )
            key = (guild_id, user_id)
            activity_at = last_speech_at or created_at
            if activity_at + self.inactivity_seconds <= now:
                self._records[key] = record
                self._delete_record(key, record)
                continue
            existing = self._records.get(key)
            if existing is not None:
                existing_activity = existing.last_speech_at or existing.created_at
                if existing_activity >= activity_at:
                    continue
                self._delete_record(key, existing)
            self._records[key] = record
            self._arm_expiry(record, activity_at=activity_at)

    @staticmethod
    def _owned_token_from_name(name: str) -> Optional[str]:
        prefix = "discord-conversation-"
        for suffix in (".wav", ".txt", ".json"):
            if name.startswith(prefix) and name.endswith(suffix):
                token = name[len(prefix) : -len(suffix)]
                if len(token) == 32 and all(
                    character in "0123456789abcdef" for character in token
                ):
                    return token
        return None

    def _cleanup_unloaded_owned_entries(self) -> None:
        active_tokens = {record.token for record in self._records.values()}
        for path in self.root.iterdir():
            name = path.name
            is_staging = (
                name.startswith(".discord-conversation-") and name.endswith(".tmp")
            )
            token = self._owned_token_from_name(name)
            if not is_staging and (token is None or token in active_tokens):
                continue
            try:
                mode = path.lstat().st_mode
                if stat.S_ISDIR(mode):
                    continue
                path.unlink()
            except FileNotFoundError:
                pass

    def _ensure_started(self) -> None:
        if not self._started:
            raise RuntimeError("conversation capture store is not started")

    def _ensure_capture_enabled(self) -> None:
        self._ensure_started()
        if not self.capture_enabled:
            raise RuntimeError("conversation capture is disabled")

    def _write_metadata(self, record: _CaptureRecord) -> None:
        payload = {
            "version": 1,
            "guild_id": record.guild_id,
            "user_id": record.user_id,
            "token": record.token,
            "created_at": record.created_at,
            "last_speech_at": record.last_speech_at,
            "data_bytes": record.data_bytes,
            "wav": record.wav_path.name,
            "transcript": record.transcript_path.name,
            "practice_markers": record.practice_markers,
        }
        temp_path = self.root / f".{record.metadata_path.name}.{uuid.uuid4().hex}.tmp"
        fd = _open_regular(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        try:
            _write_all(
                fd,
                (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"),
            )
        finally:
            os.close(fd)
        try:
            os.replace(temp_path, record.metadata_path)
        except Exception:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass
            raise
        os.chmod(record.metadata_path, 0o600)

    def _new_record(self, guild_id: str, user_id: str) -> _CaptureRecord:
        token = uuid.uuid4().hex
        stem = f"discord-conversation-{token}"
        wav_path = self.root / f"{stem}.wav"
        transcript_path = self.root / f"{stem}.txt"
        metadata_path = self.root / f"{stem}.json"
        created_paths: list[Path] = []
        key = (guild_id, user_id)
        try:
            wav_fd = _open_regular(
                wav_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
            )
            created_paths.append(wav_path)
            try:
                _write_all(wav_fd, _wav_header(0))
            finally:
                os.close(wav_fd)
            transcript_fd = _open_regular(
                transcript_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            )
            created_paths.append(transcript_path)
            os.close(transcript_fd)
            now = time.time()
            record = _CaptureRecord(
                guild_id=guild_id,
                user_id=user_id,
                token=token,
                wav_path=wav_path,
                transcript_path=transcript_path,
                metadata_path=metadata_path,
                created_at=now,
            )
            created_paths.append(metadata_path)
            self._write_metadata(record)
            self._records[key] = record
            self._arm_expiry(record, activity_at=record.created_at)
            return record
        except Exception:
            self._records.pop(key, None)
            task = self._expiry_tasks.pop(key, None)
            if task is not None and not task.done():
                task.cancel()
            self._expiry_generations.pop(key, None)
            for path in reversed(created_paths):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            raise

    def _arm_expiry(self, record: _CaptureRecord, *, activity_at: float) -> None:
        key = (record.guild_id, record.user_id)
        generation = self._expiry_generations.get(key, 0) + 1
        self._expiry_generations[key] = generation
        previous = self._expiry_tasks.pop(key, None)
        if previous is not None and not previous.done():
            previous.cancel()
        if self._loop is None:
            raise RuntimeError("conversation capture store has no event loop")

        async def _expire() -> None:
            try:
                delay = max(0.0, activity_at + self.inactivity_seconds - time.time())
                await asyncio.sleep(delay)
                await self.flush()
                if self._expiry_generations.get(key) != generation:
                    return
                current = self._records.get(key)
                if current is not record:
                    return
                self._delete_record(key, record)
            except asyncio.CancelledError:
                raise

        self._expiry_tasks[key] = self._loop.create_task(
            _expire(), name=f"discord-conversation-expiry-{record.token}"
        )

    def _delete_record(
        self,
        key: tuple[str, str],
        record: _CaptureRecord,
    ) -> None:
        self._records.pop(key, None)
        self._expiry_tasks.pop(key, None)
        self._expiry_generations.pop(key, None)
        self._pre_speech_pcm.pop(key, None)
        for path in (
            record.wav_path,
            record.transcript_path,
            record.metadata_path,
            record.metadata_path.with_suffix(".json.tmp"),
        ):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def _record(self, guild_id: str, user_id: str) -> _CaptureRecord:
        self._ensure_started()
        key = (str(guild_id), str(user_id))
        return self._records.get(key) or self._new_record(*key)

    def enqueue_pcm(self, *, guild_id: str, user_id: str, pcm: bytes) -> None:
        self._ensure_capture_enabled()
        if not pcm:
            return
        event = ("pcm", str(guild_id), str(user_id), bytes(pcm))
        try:
            self._write_queue.put_nowait(event)
        except asyncio.QueueFull:
            self.dropped_pcm_events += 1

    def _append_pcm_now(self, record: _CaptureRecord, pcm: bytes) -> None:
        usable = len(pcm) - (len(pcm) % _PCM_FRAME_BYTES)
        remaining = self.max_bytes - record.data_bytes
        write_bytes = min(usable, remaining - (remaining % _PCM_FRAME_BYTES))
        if write_bytes <= 0:
            return
        wav_fd = _open_regular(record.wav_path, os.O_RDWR)
        try:
            os.lseek(wav_fd, _WAV_HEADER_BYTES + record.data_bytes, os.SEEK_SET)
            _write_all(wav_fd, pcm[:write_bytes])
            record.data_bytes += write_bytes
            os.lseek(wav_fd, 0, os.SEEK_SET)
            _write_all(wav_fd, _wav_header(record.data_bytes))
        finally:
            os.close(wav_fd)
        self._write_metadata(record)

    def _buffer_pre_speech_pcm(
        self, guild_id: str, user_id: str, pcm: bytes
    ) -> None:
        key = (str(guild_id), str(user_id))
        usable = len(pcm) - (len(pcm) % _PCM_FRAME_BYTES)
        if usable <= 0:
            return
        limit = min(self.max_bytes, _PRE_SPEECH_PCM_BYTES)
        limit -= limit % _PCM_FRAME_BYTES
        if limit <= 0:
            return
        buffered = self._pre_speech_pcm.setdefault(key, bytearray())
        buffered.extend(pcm[:usable])
        overflow = len(buffered) - limit
        if overflow > 0:
            overflow += (-overflow) % _PCM_FRAME_BYTES
            del buffered[:overflow]

    async def note_authorized_speech(self, *, guild_id: str, user_id: str) -> None:
        self._ensure_capture_enabled()
        await self._write_queue.put(("speech", str(guild_id), str(user_id), None))

    def _note_authorized_speech_now(self, guild_id: str, user_id: str) -> None:
        record = self._record(str(guild_id), str(user_id))
        record.last_speech_at = time.time()
        self._write_metadata(record)
        self._arm_expiry(record, activity_at=record.last_speech_at)

    async def append_transcript(
        self,
        *,
        guild_id: str,
        user_id: str,
        transcript: str,
    ) -> None:
        self._ensure_capture_enabled()
        text = str(transcript or "").strip()
        if not text:
            return
        await self._write_queue.put(
            ("transcript", str(guild_id), str(user_id), text)
        )

    def _append_transcript_now(
        self,
        guild_id: str,
        user_id: str,
        text: str,
    ) -> None:
        record = self._records.get((str(guild_id), str(user_id)))
        if record is None:
            return
        encoded = (text + "\n").encode("utf-8")
        try:
            current_size = record.transcript_path.stat().st_size
        except FileNotFoundError:
            return
        if current_size >= _MAX_TRANSCRIPT_BYTES:
            return
        encoded = encoded[: max(0, _MAX_TRANSCRIPT_BYTES - current_size)]
        fd = _open_regular(record.transcript_path, os.O_WRONLY | os.O_APPEND)
        try:
            _write_all(fd, encoded)
        finally:
            os.close(fd)
        if len(record.practice_markers) >= _MAX_PRACTICE_MARKERS:
            return
        marker_matches = list(_PRACTICE_MARKER_RE.finditer(text))
        if not marker_matches:
            return
        capture_offset = round(
            record.data_bytes / (_PCM_SAMPLE_RATE * _PCM_FRAME_BYTES), 3
        )
        standalone = _STANDALONE_PRACTICE_MARKER_RE.fullmatch(text) is not None
        for match in marker_matches:
            if len(record.practice_markers) >= _MAX_PRACTICE_MARKERS:
                break
            kind = "start" if match.group(1).lower() == "start" else "finish"
            record.practice_markers.append(
                {
                    "kind": kind,
                    "source": "provider_final_transcript",
                    "capture_offset_seconds": capture_offset,
                    "standalone": standalone,
                }
            )
        self._write_metadata(record)

    async def _writer_loop(self) -> None:
        try:
            while True:
                first = await self._write_queue.get()
                events = [first]
                if first[0] == "pcm":
                    await asyncio.sleep(_WRITE_BATCH_DELAY_SECONDS)
                while len(events) < 256:
                    try:
                        events.append(self._write_queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                index = 0
                while index < len(events):
                    kind, guild_id, user_id, payload = events[index]
                    if kind == "pcm":
                        pcm_parts = [bytes(payload)]
                        index += 1
                        while index < len(events):
                            next_kind, next_guild, next_user, next_payload = events[index]
                            if (
                                next_kind != "pcm"
                                or next_guild != guild_id
                                or next_user != user_id
                            ):
                                break
                            pcm_parts.append(bytes(next_payload))
                            index += 1
                        try:
                            joined_pcm = b"".join(pcm_parts)
                            record = self._records.get((guild_id, user_id))
                            if record is None:
                                self._buffer_pre_speech_pcm(
                                    guild_id, user_id, joined_pcm
                                )
                            else:
                                await asyncio.to_thread(
                                    self._append_pcm_now, record, joined_pcm
                                )
                        except Exception:
                            self.write_errors += 1
                            logger.exception(
                                "Discord conversation evidence PCM write failed; "
                                "audio omitted"
                            )
                        continue
                    try:
                        if kind == "speech":
                            record = self._record(guild_id, user_id)
                            pre_speech = self._pre_speech_pcm.pop(
                                (guild_id, user_id), None
                            )
                            if pre_speech:
                                try:
                                    await asyncio.to_thread(
                                        self._append_pcm_now,
                                        record,
                                        bytes(pre_speech),
                                    )
                                except Exception:
                                    self.write_errors += 1
                                    logger.exception(
                                        "Discord conversation evidence pre-speech "
                                        "PCM write failed; audio omitted"
                                    )
                            self._note_authorized_speech_now(guild_id, user_id)
                        elif kind == "transcript":
                            self._append_transcript_now(
                                guild_id, user_id, str(payload)
                            )
                    except Exception:
                        self.write_errors += 1
                        logger.exception(
                            "Discord conversation evidence control write failed; "
                            "content omitted"
                        )
                    index += 1
                for _ in events:
                    self._write_queue.task_done()
        except asyncio.CancelledError:
            raise

    async def flush(self) -> None:
        await self._write_queue.join()

    async def shutdown(self) -> None:
        if not self._started:
            return
        await self.flush()
        writer_task, self._writer_task = self._writer_task, None
        if writer_task is not None and not writer_task.done():
            writer_task.cancel()
            await asyncio.gather(writer_task, return_exceptions=True)
        tasks = list(self._expiry_tasks.values())
        self._expiry_tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._loop = None
        self._pre_speech_pcm.clear()
        self._started = False
