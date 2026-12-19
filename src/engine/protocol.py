from typing import Protocol

import chess


class Engine(Protocol):
    def play(self, board: chess.Board) -> chess.Move | None: ...
