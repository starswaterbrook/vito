import time
from typing import Literal
from unittest.mock import MagicMock, call

import berserk
import pytest
from berserk.clients import Account, Bots
from berserk.exceptions import ResponseError
from requests import Response

from src.engine.protocol import Engine
from src.lichess.bot import LichessBot
from src.lichess.settings import LichessSettings


@pytest.fixture
def settings_config() -> dict[str, object]:
    return {
        "accepted_time_controls": [[60, 0], [60, 1]],
        "move_retry_attempts": 3,
        "move_retry_initial_delay_seconds": 0.3,
        "move_retry_backoff_factor": 2.0,
        "challenge_accept_retry_attempts": 2,
        "challenge_accept_retry_delay_seconds": 0.25,
    }


@pytest.fixture
def settings(settings_config: dict[str, object]) -> LichessSettings:
    return LichessSettings.from_config(settings_config)


@pytest.fixture
def client() -> MagicMock:
    lichess_client = MagicMock(spec=berserk.Client)
    lichess_client.account = MagicMock(spec=Account)
    lichess_client.bots = MagicMock(spec=Bots)
    lichess_client.account.get.return_value = {"id": "test-bot"}
    return lichess_client


@pytest.fixture
def bot(client: MagicMock, settings: LichessSettings) -> LichessBot:
    return LichessBot(MagicMock(spec=Engine), client, settings)


@pytest.fixture
def sleep(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    sleep_mock = MagicMock(spec=time.sleep)
    monkeypatch.setattr("src.lichess.bot.time.sleep", sleep_mock)
    return sleep_mock


def _response_error(status_code: int, reason: str, message: str) -> ResponseError:
    response = Response()
    response.status_code = status_code
    response.reason = reason
    response._content = f'{{"error":"{message}"}}'.encode()
    return ResponseError(response)


def _challenge(limit: object, increment: object) -> dict[str, object]:
    return {
        "id": f"challenge-{limit}-{increment}",
        "direction": "in",
        "status": "created",
        "challenger": {"name": "challenger"},
        "timeControl": {
            "type": "clock",
            "limit": limit,
            "increment": increment,
        },
    }


def test_settings_are_parsed(settings_config: dict[str, object]) -> None:
    assert LichessSettings.from_config(settings_config) == LichessSettings(
        accepted_time_controls=frozenset(((60, 0), (60, 1))),
        move_retry_attempts=3,
        move_retry_initial_delay_seconds=0.3,
        move_retry_backoff_factor=2.0,
        challenge_accept_retry_attempts=2,
        challenge_accept_retry_delay_seconds=0.25,
    )


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("accepted_time_controls", [], ValueError),
        ("accepted_time_controls", [[0, 0]], ValueError),
        ("accepted_time_controls", [[60, -1]], ValueError),
        ("move_retry_attempts", 0, ValueError),
        ("move_retry_initial_delay_seconds", -0.1, ValueError),
        ("move_retry_backoff_factor", 0.5, ValueError),
        ("challenge_accept_retry_attempts", 0, ValueError),
        ("challenge_accept_retry_delay_seconds", -0.1, ValueError),
    ],
)
def test_invalid_settings_are_rejected(
    settings_config: dict[str, object],
    key: str,
    value: object,
    error: type[Exception],
) -> None:
    settings_config[key] = value

    with pytest.raises(error):
        LichessSettings.from_config(settings_config)


@pytest.mark.parametrize("increment", [0, 1])
def test_configured_time_controls_are_accepted(
    bot: LichessBot,
    client: MagicMock,
    increment: Literal[0, 1],
) -> None:
    challenge = _challenge(60, increment)

    bot._handle_challenge(challenge)

    client.bots.accept_challenge.assert_called_once_with(challenge["id"])
    client.bots.decline_challenge.assert_not_called()


@pytest.mark.parametrize(("limit", "increment"), [(180, 0), ("60", 0), (60, None)])
def test_other_and_malformed_time_controls_are_declined(
    bot: LichessBot,
    client: MagicMock,
    limit: object,
    increment: object,
) -> None:
    challenge = _challenge(limit, increment)

    bot._handle_challenge(challenge)

    client.bots.decline_challenge.assert_called_once_with(
        challenge["id"],
        reason="timeControl",
    )
    client.bots.accept_challenge.assert_not_called()


def test_move_retry_uses_configured_attempts_and_backoff(
    bot: LichessBot,
    client: MagicMock,
    sleep: MagicMock,
) -> None:
    client.bots.make_move.side_effect = (
        ConnectionError("connection reset"),
        ConnectionError("connection reset"),
        None,
    )

    success = bot._make_move_with_retry("game", "e2e4")

    assert success is True
    assert client.bots.make_move.call_args_list == [call("game", "e2e4")] * 3
    assert sleep.call_args_list == [call(0.3), call(0.6)]


def test_move_retry_stops_after_configured_attempts(
    bot: LichessBot,
    client: MagicMock,
    sleep: MagicMock,
) -> None:
    client.bots.make_move.side_effect = ConnectionError("connection reset")

    success = bot._make_move_with_retry("game", "e2e4")

    assert success is False
    assert client.bots.make_move.call_args_list == [call("game", "e2e4")] * 3
    assert sleep.call_args_list == [call(0.3), call(0.6)]


def test_challenge_accept_retry_uses_configured_policy(
    bot: LichessBot,
    client: MagicMock,
    sleep: MagicMock,
) -> None:
    client.bots.accept_challenge.side_effect = (
        _response_error(404, "Not Found", "Not found"),
        None,
    )

    success = bot._accept_challenge_with_retry("challenge")

    assert success is True
    assert client.bots.accept_challenge.call_args_list == [call("challenge")] * 2
    sleep.assert_called_once_with(0.25)


def test_transient_failure_then_not_your_turn_is_idempotent_success(
    bot: LichessBot,
    client: MagicMock,
    sleep: MagicMock,
) -> None:
    client.bots.make_move.side_effect = (
        ConnectionError("connection reset"),
        _response_error(400, "Bad Request", "Not your turn"),
    )

    success = bot._make_move_with_retry("game", "e2e4")

    assert success is True
    assert client.bots.make_move.call_args_list == [call("game", "e2e4")] * 2
    sleep.assert_called_once_with(0.3)
