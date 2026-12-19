import logging
import time
from collections import OrderedDict
from typing import TypedDict

import chess
import numpy as np

from src.core.types import Float32Array
from src.engine.evaluator import ActionValueEvaluator
from src.engine.tablebases import TablebaseSelector


class _SearchNode(TypedDict):
    board: chess.Board
    move: chess.Move | None
    children: list["_SearchNode"]
    arriving_score: float


class _SearchEntry(TypedDict):
    node: _SearchNode
    moves: list[chess.Move]
    scores: Float32Array | None


class BeamSearchEngine:
    def __init__(
        self,
        evaluator: ActionValueEvaluator,
        tablebases: TablebaseSelector,
        *,
        time_limit: float = 0.2,
        beam_width: int = 3,
        eval_cache_size: int = 20000,
    ) -> None:
        if time_limit <= 0:
            message = "time_limit must be greater than zero"
            raise ValueError(message)
        if beam_width <= 0:
            message = "beam_width must be greater than zero"
            raise ValueError(message)
        if eval_cache_size < 0:
            message = "eval_cache_size must not be negative"
            raise ValueError(message)

        self.logger = logging.getLogger(type(self).__name__)
        self.evaluator = evaluator
        self.tablebases = tablebases
        self.time_limit = time_limit
        self.beam_width = beam_width
        self._eval_cache: OrderedDict[str, dict[str, float]] = OrderedDict()
        self._eval_cache_size = eval_cache_size

    def play(  # noqa: C901, PLR0912, PLR0915
        self, board: chess.Board
    ) -> chess.Move | None:
        started_at = time.perf_counter()
        last_log_at = started_at
        last_log_nodes = 0
        nodes_processed = 0

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None

        mate = self._find_immediate_mate(board, legal_moves)
        if mate is not None:
            return mate

        tablebase_move = self.tablebases.select_move(board)
        if tablebase_move is not None:
            return tablebase_move

        root: _SearchNode = {
            "board": board.copy(),
            "move": None,
            "children": [],
            "arriving_score": 0.0,
        }
        frontier: list[_SearchNode] = [root]
        best_root_move: chess.Move = legal_moves[0]

        while frontier and time.perf_counter() - started_at < self.time_limit:
            entries: list[_SearchEntry] = []
            requests: list[tuple[chess.Board, list[chess.Move]]] = []

            for node in frontier:
                nodes_processed += 1
                moves = list(node["board"].legal_moves)
                entry: _SearchEntry = {"node": node, "moves": moves, "scores": None}
                entries.append(entry)
                if not moves:
                    continue

                cached_scores = self._get_cached_scores(node["board"], moves)
                if cached_scores is not None:
                    entry["scores"] = cached_scores
                    continue
                requests.append((node["board"], moves))

            evaluated_scores = iter(self.evaluator.score_moves(requests))
            for entry in entries:
                if entry["scores"] is not None or not entry["moves"]:
                    continue
                evaluated_entry_scores = next(evaluated_scores)
                entry["scores"] = evaluated_entry_scores
                self._set_cached_scores(
                    entry["node"]["board"], entry["moves"], evaluated_entry_scores
                )

            next_frontier: list[_SearchNode] = []
            for entry in entries:
                node = entry["node"]
                moves = entry["moves"]
                entry_scores = entry["scores"]
                if entry_scores is None:
                    continue

                scored_moves: list[tuple[float, chess.Move]] = []
                for index, move in enumerate(moves):
                    node["board"].push(move)
                    try:
                        if node["board"].is_checkmate():
                            entry_scores[index] = 1.0
                        elif self._is_draw(node["board"]):
                            entry_scores[index] = 0.5
                    finally:
                        node["board"].pop()
                    scored_moves.append((float(entry_scores[index]), move))

                scored_moves.sort(key=lambda item: item[0], reverse=True)
                for score, move in scored_moves[: self.beam_width]:
                    child_board = node["board"].copy()
                    child_board.push(move)
                    child: _SearchNode = {
                        "board": child_board,
                        "move": move,
                        "children": [],
                        "arriving_score": score,
                    }
                    node["children"].append(child)
                    next_frontier.append(child)

            frontier = next_frontier
            now = time.perf_counter()
            if now - last_log_at >= 1.0:
                interval_nodes = nodes_processed - last_log_nodes
                interval = now - last_log_at
                self.logger.info(
                    "Processed %d nodes in %.2fs at %.1f nodes/s",
                    interval_nodes,
                    interval,
                    interval_nodes / interval,
                )
                last_log_at = now
                last_log_nodes = nodes_processed

            if root["children"]:
                best_child = max(
                    root["children"], key=lambda child: 1.0 - self._backpropagate(child)
                )
                child_move = best_child["move"]
                if child_move is not None:
                    best_root_move = child_move

        elapsed = time.perf_counter() - started_at
        self.logger.info(
            "Search processed %d nodes in %.2fs at %.1f nodes/s",
            nodes_processed,
            elapsed,
            nodes_processed / elapsed,
        )
        return best_root_move

    def _get_cached_scores(
        self,
        board: chess.Board,
        moves: list[chess.Move],
    ) -> Float32Array | None:
        if self._eval_cache_size == 0:
            return None
        key = board.fen()
        cached = self._eval_cache.get(key)
        if cached is None:
            return None
        scores: list[float] = []
        for move in moves:
            score = cached.get(move.uci())
            if score is None:
                return None
            scores.append(score)
        self._eval_cache.move_to_end(key)
        return np.array(scores, dtype=np.float32)

    def _set_cached_scores(
        self,
        board: chess.Board,
        moves: list[chess.Move],
        scores: Float32Array,
    ) -> None:
        if self._eval_cache_size == 0:
            return
        key = board.fen()
        self._eval_cache[key] = {
            move.uci(): float(score) for move, score in zip(moves, scores, strict=True)
        }
        self._eval_cache.move_to_end(key)
        while len(self._eval_cache) > self._eval_cache_size:
            self._eval_cache.popitem(last=False)

    def _backpropagate(self, node: _SearchNode) -> float:
        if not node["children"]:
            return 1.0 - node["arriving_score"]
        return max(1.0 - self._backpropagate(child) for child in node["children"])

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

    @staticmethod
    def _is_draw(board: chess.Board) -> bool:
        return board.can_claim_draw() or board.is_insufficient_material() or board.is_stalemate()
