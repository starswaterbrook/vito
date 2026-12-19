import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True)
class LichessSettings:
    accepted_time_controls: frozenset[tuple[int, int]]
    move_retry_attempts: int
    move_retry_initial_delay_seconds: float
    move_retry_backoff_factor: float
    challenge_accept_retry_attempts: int
    challenge_accept_retry_delay_seconds: float

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> Self:
        raw_time_controls = config["accepted_time_controls"]
        if not isinstance(raw_time_controls, Sequence) or isinstance(raw_time_controls, str):
            message = "accepted_time_controls must be a sequence"
            raise TypeError(message)

        time_controls = frozenset(cls._time_control(value) for value in raw_time_controls)
        if not time_controls:
            message = "accepted_time_controls must not be empty"
            raise ValueError(message)
        if len(time_controls) != len(raw_time_controls):
            message = "accepted_time_controls must not contain duplicates"
            raise ValueError(message)

        return cls(
            accepted_time_controls=time_controls,
            move_retry_attempts=cls._attempts(config, "move_retry_attempts"),
            move_retry_initial_delay_seconds=cls._non_negative_number(
                config, "move_retry_initial_delay_seconds"
            ),
            move_retry_backoff_factor=cls._backoff_factor(config),
            challenge_accept_retry_attempts=cls._attempts(
                config, "challenge_accept_retry_attempts"
            ),
            challenge_accept_retry_delay_seconds=cls._non_negative_number(
                config, "challenge_accept_retry_delay_seconds"
            ),
        )

    @classmethod
    def _time_control(cls, value: object) -> tuple[int, int]:
        if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 2:
            message = "Each accepted time control must contain limit and increment"
            raise TypeError(message)
        limit = cls._strict_integer(value[0], "time control limit")
        increment = cls._strict_integer(value[1], "time control increment")
        if limit <= 0:
            message = "Time control limit must be greater than zero"
            raise ValueError(message)
        if increment < 0:
            message = "Time control increment must not be negative"
            raise ValueError(message)
        return limit, increment

    @classmethod
    def _attempts(cls, config: Mapping[str, object], key: str) -> int:
        value = cls._strict_integer(config[key], key)
        if value < 1:
            message = f"{key} must be at least one"
            raise ValueError(message)
        return value

    @classmethod
    def _backoff_factor(cls, config: Mapping[str, object]) -> float:
        value = cls._number(config["move_retry_backoff_factor"], "move_retry_backoff_factor")
        if value < 1:
            message = "move_retry_backoff_factor must be at least one"
            raise ValueError(message)
        return value

    @classmethod
    def _non_negative_number(cls, config: Mapping[str, object], key: str) -> float:
        value = cls._number(config[key], key)
        if value < 0:
            message = f"{key} must not be negative"
            raise ValueError(message)
        return value

    @staticmethod
    def _strict_integer(value: object, name: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            message = f"{name} must be an integer"
            raise TypeError(message)
        return value

    @staticmethod
    def _number(value: object, name: str) -> float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            message = f"{name} must be numeric"
            raise TypeError(message)
        result = float(value)
        if not math.isfinite(result):
            message = f"{name} must be finite"
            raise ValueError(message)
        return result
