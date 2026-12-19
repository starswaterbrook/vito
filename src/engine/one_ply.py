import logging

import chess
import numpy as np

from src.core.types import Float32Array
from src.engine.evaluator import ActionValueEvaluator
from src.engine.tablebases import TablebaseSelector


class OnePlyEngine:
    def __init__(
        self,
        evaluator: ActionValueEvaluator,
        tablebases: TablebaseSelector,
        *,
        temperature: float | None = None,
        rng_seed: int | None = None,
    ) -> None:
        self.logger = logging.getLogger(type(self).__name__)
        self.evaluator = evaluator
        self.tablebases = tablebases
        self.temperature = temperature
        self._rng = np.random.default_rng(rng_seed)

    def play(self, board: chess.Board) -> chess.Move | None:
        moves = sorted(board.legal_moves, key=lambda move: move.uci())
        if not moves:
            return None

        mate = self._find_immediate_mate(board, moves)
        if mate is not None:
            return mate

        tablebase_move = self.tablebases.select_move(board)
        if tablebase_move is not None:
            return tablebase_move

        scores = self.evaluator.score_moves([(board, moves)])[0]
        self._score_draws(board, moves, scores)

        if np.max(scores) > 0.95:
            mate_score, mate_move = self._mate_solver(board, depth=5)
            if mate_move is not None and mate_score > 9000:
                return mate_move

        if self.temperature is not None and self.temperature > 0:
            scaled = scores / self.temperature
            scaled -= scaled.max()
            probabilities = np.exp(scaled)
            probabilities /= probabilities.sum()
            return moves[int(self._rng.choice(len(moves), p=probabilities))]

        return moves[int(np.argmax(scores))]

    def _mate_solver(
        self,
        board: chess.Board,
        depth: int,
        alpha: int = -20000,
        beta: int = 20000,
    ) -> tuple[int, chess.Move | None]:
        if board.is_checkmate():
            return -10000, None
        if self._is_draw(board) or depth == 0:
            return 0, None

        best_move: chess.Move | None = None
        for move in board.legal_moves:
            board.push(move)
            try:
                score, _ = self._mate_solver(board, depth - 1, -beta, -alpha)
            finally:
                board.pop()
            score = -score
            if score > 0:
                score -= 1
            elif score < 0:
                score += 1
            if score > alpha:
                alpha = score
                best_move = move
            if alpha >= beta:
                break
        return alpha, best_move

    @staticmethod
    def _find_immediate_mate(board: chess.Board, moves: list[chess.Move]) -> chess.Move | None:
        for move in moves:
            board.push(move)
            try:
                if board.is_checkmate():
                    return move
            finally:
                board.pop()
        return None

    @classmethod
    def _score_draws(
        cls,
        board: chess.Board,
        moves: list[chess.Move],
        scores: Float32Array,
    ) -> None:
        for index, move in enumerate(moves):
            board.push(move)
            try:
                if cls._is_draw(board):
                    scores[index] = 0.5
            finally:
                board.pop()

    @staticmethod
    def _is_draw(board: chess.Board) -> bool:
        return board.can_claim_draw() or board.is_insufficient_material() or board.is_stalemate()
