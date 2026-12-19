from collections.abc import Mapping

import chess
import numpy as np

from src.core.types import Float32Array


class PositionCodec:
    def __init__(self, config: Mapping[str, object]) -> None:
        self._files = self._string_setting(config, "files")
        self._ranks = self._string_setting(config, "ranks")
        self._white_pawn_promotion_rank = self._rank_setting(config, "white_pawn_promotion_rank")
        self._white_pawn_promotion_target_rank = self._rank_setting(
            config, "white_pawn_promotion_target_rank"
        )
        self._black_pawn_promotion_rank = self._rank_setting(config, "black_pawn_promotion_rank")
        self._black_pawn_promotion_target_rank = self._rank_setting(
            config, "black_pawn_promotion_target_rank"
        )
        self._max_file_delta_for_pawn_promotion = self._integer_setting(
            config, "max_file_delta_for_pawn_promotion"
        )
        if not 0 <= self._max_file_delta_for_pawn_promotion < len(self._files):
            message = "max_file_delta_for_pawn_promotion must be in [0, 7]"
            raise ValueError(message)

        self._all_uci_moves = tuple(self._build_all_uci_moves())
        if len(self._all_uci_moves) != len(set(self._all_uci_moves)):
            message = "Codec configuration generates duplicate moves"
            raise ValueError(message)
        self._uci_to_index = {move: index for index, move in enumerate(self._all_uci_moves)}

    def encode(self, board: chess.Board) -> Float32Array:
        flip = board.turn == chess.BLACK
        if flip:
            board = board.mirror()

        squares = np.zeros((64, 18), dtype=np.float32)

        us = chess.WHITE
        them = chess.BLACK

        for color in [chess.WHITE, chess.BLACK]:
            offset = 0 if color == chess.WHITE else 6
            for pt in [
                chess.PAWN,
                chess.KNIGHT,
                chess.BISHOP,
                chess.ROOK,
                chess.QUEEN,
                chess.KING,
            ]:
                for sq in board.pieces(pt, color):
                    squares[sq, offset + pt - 1] = 1.0

        if board.ep_square is not None and board.has_legal_en_passant():
            squares[board.ep_square, 12] = 1.0

        squares[:, 13] = 1.0 if board.has_kingside_castling_rights(us) else 0.0
        squares[:, 14] = 1.0 if board.has_queenside_castling_rights(us) else 0.0
        squares[:, 15] = 1.0 if board.has_kingside_castling_rights(them) else 0.0
        squares[:, 16] = 1.0 if board.has_queenside_castling_rights(them) else 0.0
        squares[:, 17] = board.halfmove_clock / 100.0

        return squares

    def uci_to_vector(self, uci_move: str) -> Float32Array:
        index = self.uci_to_index(uci_move)
        one_hot_vector = np.zeros(len(self._all_uci_moves), dtype=np.float32)
        one_hot_vector[index] = 1.0
        return one_hot_vector

    def uci_to_index(self, uci_move: str) -> int:
        index = self._uci_to_index.get(uci_move)
        if index is None:
            message = f"Unknown UCI move: {uci_move}"
            raise KeyError(message)
        return int(index)

    def vector_to_uci(self, vector: Float32Array) -> str:
        nonzero_indices = np.flatnonzero(vector)
        return self._all_uci_moves[int(nonzero_indices[0])]

    def _build_all_uci_moves(self) -> list[str]:
        non_promotion_moves = self._enumerate_non_promotion_moves()
        promotion_moves = self._enumerate_promotion_moves()
        return non_promotion_moves + promotion_moves

    def _enumerate_non_promotion_moves(self) -> list[str]:
        moves: list[str] = []
        for from_file in range(len(self._files)):
            for from_rank in range(len(self._ranks)):
                for to_file in range(len(self._files)):
                    for to_rank in range(len(self._ranks)):
                        if from_file == to_file and from_rank == to_rank:
                            continue
                        if self._is_queen_move(
                            from_file, from_rank, to_file, to_rank
                        ) or self._is_knight_move(from_file, from_rank, to_file, to_rank):
                            moves.append(
                                self._square_name(from_file, from_rank)
                                + self._square_name(to_file, to_rank)
                            )
        return moves

    def _enumerate_promotion_moves(self) -> list[str]:
        moves: list[str] = []
        for from_file in range(len(self._files)):
            for to_file in range(len(self._files)):
                if abs(to_file - from_file) > self._max_file_delta_for_pawn_promotion:
                    continue
                white_move = self._square_name(
                    from_file, self._white_pawn_promotion_rank
                ) + self._square_name(to_file, self._white_pawn_promotion_target_rank)
                moves.extend(white_move + piece for piece in ("q", "r", "b", "n"))
                black_move = self._square_name(
                    from_file, self._black_pawn_promotion_rank
                ) + self._square_name(to_file, self._black_pawn_promotion_target_rank)
                moves.extend(black_move + piece for piece in ("q", "r", "b", "n"))
        return moves

    @staticmethod
    def _is_queen_move(from_file: int, from_rank: int, to_file: int, to_rank: int) -> bool:
        file_delta = to_file - from_file
        rank_delta = to_rank - from_rank
        same_file = file_delta == 0
        same_rank = rank_delta == 0
        same_diagonal = abs(file_delta) == abs(rank_delta)
        return same_file or same_rank or same_diagonal

    @staticmethod
    def _is_knight_move(from_file: int, from_rank: int, to_file: int, to_rank: int) -> bool:
        file_delta = abs(to_file - from_file)
        rank_delta = abs(to_rank - from_rank)
        return sorted([file_delta, rank_delta]) == [1, 2]

    def _square_name(self, file_index: int, rank_index: int) -> str:
        return self._files[file_index] + self._ranks[rank_index]

    @property
    def moves(self) -> tuple[str, ...]:
        return self._all_uci_moves

    @staticmethod
    def _string_setting(config: Mapping[str, object], key: str) -> str:
        value = config[key]
        if not isinstance(value, str):
            message = f"{key} must be a string"
            raise TypeError(message)
        if len(value) != 8 or len(set(value)) != 8:
            message = f"{key} must contain eight unique symbols"
            raise ValueError(message)
        return value

    def _rank_setting(self, config: Mapping[str, object], key: str) -> int:
        value = self._integer_setting(config, key)
        if not 0 <= value < len(self._ranks):
            message = f"{key} must identify a configured rank"
            raise ValueError(message)
        return value

    @staticmethod
    def _integer_setting(config: Mapping[str, object], key: str) -> int:
        value = config[key]
        if not isinstance(value, int) or isinstance(value, bool):
            message = f"{key} must be an integer"
            raise TypeError(message)
        return value
