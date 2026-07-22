"""Tests for opt-in Discord voice auto-join."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.gateway._plugin_adapter_loader import load_plugin_adapter


discord_adapter = load_plugin_adapter("discord")
DiscordAdapter = discord_adapter.DiscordAdapter
_apply_yaml_config = discord_adapter._apply_yaml_config


def _config(raw):
    adapter = object.__new__(DiscordAdapter)
    adapter.config = SimpleNamespace(extra={"auto_join": raw})
    return adapter._load_voice_auto_join_config()


def _fixture():
    guild = SimpleNamespace(id=77, name="Life OS")
    voice = SimpleNamespace(id=200, guild=guild, name="Office voice")
    text = SimpleNamespace(
        id=300,
        guild=guild,
        name="mirrel-office",
        topic="Private office",
        type="text",
    )
    member = SimpleNamespace(
        id=100,
        guild=guild,
        display_name="Hiro",
        name="Hiro",
        bot=False,
        voice=SimpleNamespace(channel=voice),
    )
    adapter = object.__new__(DiscordAdapter)
    adapter.platform = discord_adapter.Platform.DISCORD
    adapter._voice_auto_join_cfg = {
        "enabled": True,
        "user_ids": {"100"},
        "voice_channel_ids": {"200"},
        "text_channel_id": "300",
    }
    adapter._client = SimpleNamespace(user=object(), get_channel=lambda channel_id: text)
    adapter._voice_clients = {}
    adapter._voice_text_channels = {}
    adapter._voice_auto_join_sessions = {}
    adapter._allowed_user_ids = {"100"}
    adapter._is_allowed_user = MagicMock(return_value=True)
    adapter._realtime_voice_cfg = SimpleNamespace(enabled=True)
    adapter._voice_input_callback = None
    adapter._on_voice_disconnect = None
    adapter._realtime_turn_callback = None
    adapter._realtime_transcript_callback = None
    adapter._voice_mode_getter = None
    adapter.gateway_runner = SimpleNamespace(
        _handle_voice_channel_input=AsyncMock(),
        _handle_voice_timeout_cleanup=AsyncMock(),
        _handle_realtime_turn=AsyncMock(),
        _handle_realtime_transcript=AsyncMock(),
        _effective_voice_mode=MagicMock(return_value="bidi"),
    )
    adapter.join_voice_channel = AsyncMock(return_value=True)
    adapter.leave_voice_channel = AsyncMock()
    before = SimpleNamespace(channel=None)
    after = SimpleNamespace(channel=voice)
    return adapter, member, before, after, voice, text


def test_auto_join_config_is_disabled_by_default_and_fails_closed():
    assert _config({})["enabled"] is False
    assert _config({"enabled": True, "user_ids": ["100"]})["enabled"] is False
    assert _config({
        "enabled": True,
        "user_ids": "not-an-id",
        "voice_channel_ids": ["200"],
        "text_channel_id": "300",
    })["enabled"] is False


def test_auto_join_config_accepts_cli_json_arrays_and_collapsed_single_ids():
    cfg = _config({
        "enabled": True,
        "user_ids": '["100", "101"]',
        "voice_channel_ids": '["200"]',
        "text_channel_id": "300",
    })

    assert cfg["enabled"] is True
    assert cfg["user_ids"] == {"100", "101"}
    assert cfg["voice_channel_ids"] == {"200"}
    collapsed = _config({
        "enabled": True,
        "user_ids": 100,
        "voice_channel_ids": 200,
        "text_channel_id": "300",
    })
    assert collapsed["enabled"] is True
    assert collapsed["user_ids"] == {"100"}
    assert collapsed["voice_channel_ids"] == {"200"}
    assert _config({
        "enabled": True,
        "user_ids": "100,101",
        "voice_channel_ids": 200,
        "text_channel_id": "300",
    })["enabled"] is False


def test_auto_join_config_normalizes_valid_snowflakes():
    cfg = _config({
        "enabled": True,
        "user_ids": [100, " 101 "],
        "voice_channel_ids": [200, "201"],
        "text_channel_id": 300,
    })

    assert cfg == {
        "enabled": True,
        "user_ids": {"100", "101"},
        "voice_channel_ids": {"200", "201"},
        "text_channel_id": "300",
    }


def test_auto_join_config_rejects_entire_partially_malformed_allowlist():
    cfg = _config({
        "enabled": True,
        "user_ids": ["100", "*", False],
        "voice_channel_ids": ["200"],
        "text_channel_id": "300",
    })

    assert cfg["enabled"] is False
    assert cfg["user_ids"] == set()


def test_yaml_bridge_seeds_top_level_auto_join_without_mutating_input():
    raw = {
        "enabled": True,
        "user_ids": ["100"],
        "voice_channel_ids": ["200"],
        "text_channel_id": "300",
    }
    seeded = _apply_yaml_config({}, {"auto_join": raw})

    assert seeded["auto_join"] == raw
    assert seeded["auto_join"] is not raw


def test_yaml_bridge_accepts_registry_extra_shape():
    raw = {
        "enabled": True,
        "user_ids": ["100"],
        "voice_channel_ids": ["200"],
        "text_channel_id": "300",
    }

    seeded = _apply_yaml_config({}, {"extra": {"auto_join": raw}})

    assert seeded["auto_join"] == raw
    assert seeded["auto_join"] is not raw


@pytest.mark.asyncio
async def test_allowed_user_join_binds_source_and_connects():
    adapter, member, before, after, voice, _text = _fixture()
    runner = adapter.gateway_runner

    assert await adapter._maybe_auto_join_voice(member, before, after) is True

    adapter._is_allowed_user.assert_called_once_with("100", author=member, guild=member.guild)
    adapter.join_voice_channel.assert_awaited_once()
    args = adapter.join_voice_channel.await_args
    assert args.args == (voice,)
    assert args.kwargs["realtime_user_id"] == "100"
    assert args.kwargs["expected_voice_member"] is member
    assert args.kwargs["linked_text_channel_id"] == 300
    assert args.kwargs["auto_join_owner_id"] == "100"
    source = args.kwargs["realtime_source"]
    assert source["platform"] == "discord"
    assert source["chat_id"] == "300"
    assert source["chat_name"] == "Life OS / #mirrel-office"
    assert source["chat_type"] == "group"
    assert source["user_id"] == "100"
    assert source["user_name"] == "Hiro"
    assert source["scope_id"] == "77"
    assert source["guild_id"] == "77"
    assert source["role_authorized"] is False
    assert adapter._realtime_turn_callback is runner._handle_realtime_turn
    assert adapter._voice_input_callback is runner._handle_voice_channel_input
    assert adapter._voice_mode_getter("300") == "bidi"
    runner._effective_voice_mode.assert_called_once_with(
        discord_adapter.Platform.DISCORD, "300"
    )


@pytest.mark.asyncio
async def test_auto_join_fails_closed_without_gateway_voice_bridge():
    adapter, member, before, after, _voice, _text = _fixture()
    adapter.gateway_runner = None

    assert await adapter._maybe_auto_join_voice(member, before, after) is False
    adapter.join_voice_channel.assert_not_awaited()



@pytest.mark.asyncio
async def test_auto_join_rejects_user_not_in_explicit_auto_join_allowlist():
    adapter, member, before, after, _voice, _text = _fixture()
    member.id = 999

    assert await adapter._maybe_auto_join_voice(member, before, after) is False
    adapter._is_allowed_user.assert_not_called()
    adapter.join_voice_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_auto_join_rejects_globally_unauthorized_user():
    adapter, member, before, after, _voice, _text = _fixture()
    adapter._is_allowed_user.return_value = False

    assert await adapter._maybe_auto_join_voice(member, before, after) is False
    adapter.join_voice_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_auto_join_rejects_unapproved_voice_channel():
    adapter, member, before, after, _voice, _text = _fixture()
    after.channel.id = 999

    assert await adapter._maybe_auto_join_voice(member, before, after) is False
    adapter.join_voice_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_auto_join_rejects_missing_linked_text_channel():
    adapter, member, before, after, _voice, _text = _fixture()
    adapter._client.get_channel = lambda _channel_id: None

    assert await adapter._maybe_auto_join_voice(member, before, after) is False
    adapter.join_voice_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_auto_join_rejects_non_text_destination():
    adapter, member, before, after, _voice, text = _fixture()
    text.type = "voice"

    assert await adapter._maybe_auto_join_voice(member, before, after) is False
    adapter.join_voice_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_duplicate_event_does_not_rejoin_connected_channel():
    adapter, member, before, after, voice, _text = _fixture()
    adapter._voice_clients[77] = SimpleNamespace(
        channel=voice,
        is_connected=lambda: True,
    )

    assert await adapter._maybe_auto_join_voice(member, before, after) is False
    adapter.join_voice_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_in_flight_duplicate_event_is_ignored():
    adapter, member, before, after, _voice, _text = _fixture()
    adapter._voice_auto_join_pending = {77}

    assert await adapter._maybe_auto_join_voice(member, before, after) is False
    adapter.join_voice_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_role_authorization_is_recorded_in_bound_source():
    adapter, member, before, after, _voice, _text = _fixture()
    role = SimpleNamespace(id=55)
    member.roles = [role]
    adapter._allowed_user_ids = set()
    adapter._allowed_role_ids = {55}

    assert await adapter._maybe_auto_join_voice(member, before, after) is True
    source = adapter.join_voice_channel.await_args.kwargs["realtime_source"]
    assert source["role_authorized"] is True


@pytest.mark.asyncio
async def test_failed_join_restores_previous_text_binding():
    adapter, member, before, after, _voice, _text = _fixture()
    adapter._voice_text_channels[77] = 444
    adapter.join_voice_channel.return_value = False

    assert await adapter._maybe_auto_join_voice(member, before, after) is False
    assert adapter._voice_text_channels[77] == 444


@pytest.mark.asyncio
async def test_join_rejects_stale_member_voice_state_inside_guild_lock(monkeypatch):
    adapter, member, _before, _after, voice, _text = _fixture()
    monkeypatch.setattr(discord_adapter, "DISCORD_AVAILABLE", True)
    adapter._client = object()
    adapter._voice_locks = {}
    adapter._realtime_voice_cfg = SimpleNamespace(enabled=False)
    member.voice.channel = None

    joined = await DiscordAdapter.join_voice_channel(
        adapter,
        voice,
        expected_voice_member=member,
    )

    assert joined is False


@pytest.mark.asyncio
async def test_join_publishes_text_and_realtime_bindings_together_under_lock(monkeypatch):
    adapter, member, _before, _after, voice, _text = _fixture()
    monkeypatch.setattr(discord_adapter, "DISCORD_AVAILABLE", True)
    adapter._client = object()
    adapter._voice_locks = {}
    adapter._realtime_voice_cfg = SimpleNamespace(enabled=False)
    adapter._voice_clients = {
        77: SimpleNamespace(channel=voice, is_connected=lambda: True)
    }
    adapter._voice_receivers = {}
    adapter._realtime_voice_user_ids = {}
    adapter._voice_sources = {}
    adapter._voice_text_channels = {}
    adapter._voice_auto_join_sessions = {}
    adapter._reset_voice_timeout = MagicMock()
    source = {"platform": "discord", "chat_id": "300"}

    joined = await DiscordAdapter.join_voice_channel(
        adapter,
        voice,
        realtime_user_id="100",
        realtime_source=source,
        expected_voice_member=member,
        linked_text_channel_id=300,
        auto_join_owner_id="100",
    )

    assert joined is True
    assert adapter._voice_text_channels[77] == 300
    assert adapter._realtime_voice_user_ids[77] == "100"
    assert adapter._voice_sources[77] == source
    assert adapter._voice_auto_join_sessions[77] == ("100", "200")


@pytest.mark.asyncio
async def test_auto_join_owner_leave_disconnects_and_clears_tracking():
    adapter, member, _before, _after, voice, _text = _fixture()
    adapter._voice_auto_join_sessions[77] = ("100", "200")
    before = SimpleNamespace(channel=voice)
    after = SimpleNamespace(channel=None)

    assert await adapter._maybe_auto_leave_voice(member, before, after) is True
    adapter.leave_voice_channel.assert_awaited_once_with(77)
    assert 77 not in adapter._voice_auto_join_sessions


@pytest.mark.asyncio
async def test_other_user_leave_does_not_disconnect_auto_joined_session():
    adapter, member, _before, _after, voice, _text = _fixture()
    adapter._voice_auto_join_sessions[77] = ("100", "200")
    member.id = 999

    assert await adapter._maybe_auto_leave_voice(
        member,
        SimpleNamespace(channel=voice),
        SimpleNamespace(channel=None),
    ) is False
    adapter.leave_voice_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_move_to_new_approved_channel_does_not_disconnect_after_rebind():
    adapter, member, _before, _after, voice, _text = _fixture()
    new_voice = SimpleNamespace(id=201, guild=member.guild, name="Other approved")
    # Auto-join runs before auto-leave and atomically updates this tracking.
    adapter._voice_auto_join_sessions[77] = ("100", "201")

    assert await adapter._maybe_auto_leave_voice(
        member,
        SimpleNamespace(channel=voice),
        SimpleNamespace(channel=new_voice),
    ) is False
    adapter.leave_voice_channel.assert_not_awaited()
