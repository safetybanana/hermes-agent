"""Privacy and lifecycle tests for temporary Discord conversation evidence."""

import asyncio
import json
import stat
import wave

import pytest


@pytest.mark.asyncio
async def test_conversation_capture_writes_private_pcm_and_duplicate_transcript(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    store = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=1_048_576,
    )
    await store.start()

    pcm = b"\x01\x00" * 480  # 20 ms, 24 kHz mono PCM16
    store.enqueue_pcm(guild_id="guild-1", user_id="user-1", pcm=pcm)
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await store.append_transcript(
        guild_id="guild-1",
        user_id="user-1",
        transcript="First provider transcript.",
    )
    await store.flush()

    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    wav_files = list(root.glob("*.wav"))
    transcript_files = list(root.glob("*.txt"))
    metadata_files = list(root.glob("*.json"))
    assert len(wav_files) == len(transcript_files) == len(metadata_files) == 1
    for path in (*wav_files, *transcript_files, *metadata_files):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    with wave.open(str(wav_files[0]), "rb") as recording:
        assert recording.getframerate() == 24_000
        assert recording.getnchannels() == 1
        assert recording.getsampwidth() == 2
        assert recording.readframes(480) == pcm
    assert transcript_files[0].read_text() == "First provider transcript.\n"
    metadata = json.loads(metadata_files[0].read_text())
    assert metadata["guild_id"] == "guild-1"
    assert metadata["user_id"] == "user-1"
    assert metadata["last_speech_at"] is not None

    await store.shutdown()


@pytest.mark.asyncio
async def test_provider_practice_markers_are_timestamped_in_private_metadata(tmp_path):
    from plugins.platforms.discord.conversation_capture import DiscordConversationCaptureStore

    root = tmp_path / "conversation-evidence"
    store = DiscordConversationCaptureStore(root=root, inactivity_seconds=1200, max_bytes=1_048_576)
    await store.start()
    frame = b"\x01\x00" * 480
    store.enqueue_pcm(guild_id="guild-1", user_id="user-1", pcm=frame)
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await store.append_transcript(guild_id="guild-1", user_id="user-1", transcript="Okay, practice start.")
    store.enqueue_pcm(guild_id="guild-1", user_id="user-1", pcm=frame)
    await store.append_transcript(guild_id="guild-1", user_id="user-1", transcript="Practice end.")
    await store.flush()

    metadata = json.loads(next(root.glob("*.json")).read_text())
    assert metadata["practice_markers"] == [
        {"kind": "start", "source": "provider_final_transcript", "capture_offset_seconds": 0.02, "standalone": True},
        {"kind": "finish", "source": "provider_final_transcript", "capture_offset_seconds": 0.04, "standalone": True},
    ]
    await store.shutdown()


@pytest.mark.asyncio
async def test_transcript_without_marker_does_not_invent_practice_boundary(tmp_path):
    from plugins.platforms.discord.conversation_capture import DiscordConversationCaptureStore

    root = tmp_path / "conversation-evidence"
    store = DiscordConversationCaptureStore(root=root, inactivity_seconds=1200, max_bytes=1_048_576)
    await store.start()
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await store.append_transcript(
        guild_id="guild-1",
        user_id="user-1",
        transcript="Practice started, but practice finishing is not an exact marker.",
    )
    await store.flush()
    metadata = json.loads(next(root.glob("*.json")).read_text())
    assert metadata["practice_markers"] == []
    await store.shutdown()


@pytest.mark.asyncio
async def test_embedded_practice_phrase_is_recorded_but_not_trusted_as_standalone(tmp_path):
    from plugins.platforms.discord.conversation_capture import DiscordConversationCaptureStore

    root = tmp_path / "conversation-evidence"
    store = DiscordConversationCaptureStore(root=root, inactivity_seconds=1200, max_bytes=1_048_576)
    await store.start()
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await store.append_transcript(
        guild_id="guild-1",
        user_id="user-1",
        transcript="I said practice start and continued answering.",
    )
    await store.flush()
    metadata = json.loads(next(root.glob("*.json")).read_text())
    assert metadata["practice_markers"] == [
        {
            "kind": "start",
            "source": "provider_final_transcript",
            "capture_offset_seconds": 0.0,
            "standalone": False,
        }
    ]
    await store.shutdown()


@pytest.mark.asyncio
async def test_authorized_speech_resets_inactivity_but_transcript_does_not(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    store = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=0.05,
        max_bytes=1_048_576,
    )
    await store.start()
    store.enqueue_pcm(guild_id="guild-1", user_id="user-1", pcm=b"\x01\x00" * 480)
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")

    await asyncio.sleep(0.03)
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await asyncio.sleep(0.03)
    assert list(root.glob("*"))

    await store.append_transcript(
        guild_id="guild-1",
        user_id="user-1",
        transcript="Transcript traffic is not speech activity.",
    )
    await asyncio.sleep(0.04)
    assert list(root.glob("*")) == []

    # A provider transcript may arrive after the retention deadline. It must
    # not recreate an evidence group in the absence of new authorized speech.
    await store.append_transcript(
        guild_id="guild-1",
        user_id="user-1",
        transcript="Late provider transcript.",
    )
    await store.flush()
    assert list(root.glob("*")) == []

    # Real input PCM can continue while the user is silent. After expiry it
    # stays only in a bounded pre-speech buffer and must not recreate files.
    next_utterance_start = b"\x02\x00" * 480
    store.enqueue_pcm(
        guild_id="guild-1", user_id="user-1", pcm=next_utterance_start
    )
    await store.flush()
    assert list(root.glob("*")) == []

    # Once authorized speech is confirmed, that bounded pre-roll becomes the
    # beginning of the new evidence group.
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await store.flush()
    wav_path = next(root.glob("*.wav"))
    with wave.open(str(wav_path), "rb") as wav_file:
        assert wav_file.readframes(wav_file.getnframes()) == next_utterance_start

    await store.shutdown()


@pytest.mark.asyncio
async def test_restart_resumes_capture_and_cleanup_without_touching_unowned_files(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    first = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=0.12,
        max_bytes=1_048_576,
    )
    await first.start()
    pcm = b"\x02\x00" * 480
    first.enqueue_pcm(guild_id="guild-1", user_id="user-1", pcm=pcm)
    await first.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await first.shutdown()

    unrelated = root / "keep-me.txt"
    unrelated.write_text("not owned by the capture store")
    await asyncio.sleep(0.02)

    restarted = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=0.12,
        max_bytes=1_048_576,
    )
    await restarted.start()
    restarted.enqueue_pcm(guild_id="guild-1", user_id="user-1", pcm=pcm)
    await restarted.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await restarted.flush()

    wav_files = list(root.glob("*.wav"))
    assert len(wav_files) == 1
    with wave.open(str(wav_files[0]), "rb") as recording:
        assert recording.getnframes() == 960
        assert recording.readframes(960) == pcm + pcm

    await asyncio.sleep(0.14)
    assert unrelated.read_text() == "not owned by the capture store"
    assert list(root.glob("*.wav")) == []
    assert list(root.glob("*.json")) == []
    # The unrelated file shares the transcript suffix but is not referenced by
    # owned metadata, so it must survive cleanup.
    assert list(root.glob("*.txt")) == [unrelated]

    await restarted.shutdown()


@pytest.mark.asyncio
async def test_restart_removes_corrupt_owned_entries_but_preserves_unrelated_files(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    root.mkdir()
    token = "a" * 32
    (root / f"discord-conversation-{token}.json").write_text("not json")
    (root / f"discord-conversation-{token}.wav").write_bytes(b"partial")
    (root / f"discord-conversation-{token}.txt").write_text("private fragment")
    stale_temp = root / f".discord-conversation-{token}.json.{'b' * 32}.tmp"
    stale_temp.write_text("private metadata")
    unrelated = root / "keep-me.txt"
    unrelated.write_text("unrelated")

    store = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=1_048_576,
    )
    await store.start()

    assert unrelated.read_text() == "unrelated"
    assert sorted(path.name for path in root.iterdir()) == ["keep-me.txt"]
    await store.shutdown()


@pytest.mark.asyncio
async def test_symlinked_capture_root_fails_closed(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    actual = tmp_path / "actual"
    actual.mkdir()
    root = tmp_path / "conversation-evidence"
    root.symlink_to(actual, target_is_directory=True)
    store = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=1_048_576,
    )

    with pytest.raises(RuntimeError, match="symlinked ancestor"):
        await store.start()


@pytest.mark.asyncio
async def test_initial_manifest_failure_rolls_back_private_pair(tmp_path, monkeypatch):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    store = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=1_048_576,
    )
    await store.start()

    def fail_manifest(_record):
        raise OSError("simulated manifest failure")

    monkeypatch.setattr(store, "_write_metadata", fail_manifest)
    store.enqueue_pcm(guild_id="guild-1", user_id="user-1", pcm=b"\x01\x00" * 480)
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await store.flush()

    assert store.write_errors == 1
    assert list(root.iterdir()) == []
    await store.shutdown()


@pytest.mark.asyncio
async def test_pcm_failure_does_not_swallow_following_speech_reset(tmp_path, monkeypatch):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    store = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=0.12,
        max_bytes=1_048_576,
    )
    await store.start()
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await store.flush()
    await asyncio.sleep(0.06)

    def fail_pcm(_record, _pcm):
        raise OSError("simulated PCM write failure")

    monkeypatch.setattr(store, "_append_pcm_now", fail_pcm)
    store.enqueue_pcm(guild_id="guild-1", user_id="user-1", pcm=b"\x01\x00" * 480)
    await store.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await store.flush()

    await asyncio.sleep(0.08)
    assert list(root.glob("*.json"))
    await asyncio.sleep(0.06)
    assert list(root.iterdir()) == []
    assert store.write_errors == 1
    await store.shutdown()


@pytest.mark.asyncio
async def test_disabled_capture_still_expires_retained_evidence(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    enabled = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=0.10,
        max_bytes=1_048_576,
    )
    await enabled.start()
    await enabled.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await enabled.flush()
    await enabled.shutdown()

    disabled = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=0.10,
        max_bytes=1_048_576,
        capture_enabled=False,
    )
    await disabled.start()
    with pytest.raises(RuntimeError, match="disabled"):
        disabled.enqueue_pcm(
            guild_id="guild-1", user_id="user-1", pcm=b"\x01\x00" * 480
        )
    await asyncio.sleep(0.12)
    assert list(root.iterdir()) == []
    await disabled.shutdown()


@pytest.mark.asyncio
async def test_restart_repairs_private_modes(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    first = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=1_048_576,
    )
    await first.start()
    await first.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await first.flush()
    await first.shutdown()
    root.chmod(0o755)
    for path in root.iterdir():
        path.chmod(0o644)

    restarted = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=1_048_576,
    )
    await restarted.start()
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    for path in root.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    await restarted.shutdown()


@pytest.mark.asyncio
async def test_symlinked_capture_ancestor_fails_closed(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    actual_parent = tmp_path / "actual-parent"
    actual_parent.mkdir()
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(actual_parent, target_is_directory=True)
    store = DiscordConversationCaptureStore(
        root=linked_parent / "conversation-evidence",
        inactivity_seconds=1200,
        max_bytes=1_048_576,
    )

    with pytest.raises(RuntimeError, match="symlinked ancestor"):
        await store.start()
    assert list(actual_parent.iterdir()) == []


@pytest.mark.asyncio
async def test_restart_deletes_owned_group_with_invalid_wav_header(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    first = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=1_048_576,
    )
    await first.start()
    await first.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await first.flush()
    await first.shutdown()
    wav_path = next(root.glob("*.wav"))
    wav_path.write_bytes(b"NOT_A_WAVE" + (b"\x00" * 64))
    wav_path.chmod(0o600)

    restarted = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=1_048_576,
    )
    await restarted.start()
    assert list(root.iterdir()) == []
    await restarted.shutdown()


@pytest.mark.asyncio
async def test_restart_deletes_owned_group_with_over_cap_valid_wav(tmp_path):
    from plugins.platforms.discord.conversation_capture import (
        DiscordConversationCaptureStore,
    )

    root = tmp_path / "conversation-evidence"
    max_bytes = 1_048_576
    first = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=max_bytes,
    )
    await first.start()
    await first.note_authorized_speech(guild_id="guild-1", user_id="user-1")
    await first.flush()
    await first.shutdown()
    wav_path = next(root.glob("*.wav"))
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24_000)
        wav_file.writeframes(b"\x00\x00" * ((max_bytes // 2) + 1))
    wav_path.chmod(0o600)

    restarted = DiscordConversationCaptureStore(
        root=root,
        inactivity_seconds=1200,
        max_bytes=max_bytes,
    )
    await restarted.start()
    assert list(root.iterdir()) == []
    await restarted.shutdown()
