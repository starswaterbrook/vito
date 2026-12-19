import logging
import os
from pathlib import Path

import chess
import chess.gaviota
import chess.syzygy


class TablebaseSelector:
    def __init__(self, path: Path | str | None = None) -> None:
        self.logger = logging.getLogger(type(self).__name__)
        configured_path = path or os.environ.get("TABLEBASES_PATH")
        self._gaviota: chess.gaviota.NativeTablebase | chess.gaviota.PythonTablebase | None = None
        self._syzygy: chess.syzygy.Tablebase | None = None

        if configured_path is None:
            return

        root = Path(configured_path)
        try:
            self._gaviota = chess.gaviota.open_tablebase(str(root / "gaviota"))
        except OSError as error:
            self.logger.warning("Failed to open Gaviota tablebases: %s", error)

        try:
            self._syzygy = chess.syzygy.open_tablebase(str(root / "syzygy"))
        except OSError as error:
            self.logger.warning("Failed to open Syzygy tablebases: %s", error)

    def select_move(self, board: chess.Board) -> chess.Move | None:
        piece_count = len(board.piece_map())
        if self._gaviota is not None and piece_count <= 4:
            move = self._select_gaviota_move(board)
            if move is not None:
                return move
        if self._syzygy is not None and piece_count <= 5:
            return self._select_syzygy_move(board)
        return None

    def close(self) -> None:
        if self._gaviota is not None:
            self._gaviota.close()
        if self._syzygy is not None:
            self._syzygy.close()

    def _select_gaviota_move(self, board: chess.Board) -> chess.Move | None:
        gaviota = self._gaviota
        try:
            if gaviota is None or gaviota.probe_dtm(board) <= 0:
                return None

            best_move: chess.Move | None = None
            best_reply_dtm: int | None = None
            for move in board.legal_moves:
                board.push(move)
                try:
                    if board.is_checkmate():
                        return move
                    if board.can_claim_draw() or board.is_repetition(2):
                        continue
                    reply_dtm = gaviota.probe_dtm(board)
                    if reply_dtm < 0 and (best_reply_dtm is None or reply_dtm > best_reply_dtm):
                        best_reply_dtm = reply_dtm
                        best_move = move
                except (KeyError, OSError) as error:
                    self.logger.debug("Gaviota move probe failed: %s", error)
                    continue
                finally:
                    board.pop()
        except (KeyError, OSError) as error:
            self.logger.warning("Gaviota probe failed: %s", error)
            return None
        else:
            return best_move

    def _select_syzygy_move(self, board: chess.Board) -> chess.Move | None:
        syzygy = self._syzygy
        try:
            if syzygy is None or syzygy.probe_wdl(board) <= 0:
                return None

            best_move: chess.Move | None = None
            best_score: tuple[int, int] | None = None
            for move in board.legal_moves:
                moving_piece = board.piece_at(move.from_square)
                is_zeroing = board.is_capture(move) or (
                    moving_piece is not None and moving_piece.piece_type == chess.PAWN
                )
                board.push(move)
                try:
                    if board.is_checkmate():
                        return move
                    if board.can_claim_draw() or board.is_repetition(2):
                        continue
                    reply_wdl = syzygy.probe_wdl(board)
                    if reply_wdl >= 0:
                        continue
                    reply_dtz = syzygy.probe_dtz(board)
                    score = (-reply_wdl, 0 if is_zeroing else reply_dtz)
                    if best_score is None or score > best_score:
                        best_score = score
                        best_move = move
                except (KeyError, OSError) as error:
                    self.logger.debug("Syzygy move probe failed: %s", error)
                    continue
                finally:
                    board.pop()
        except (KeyError, OSError) as error:
            self.logger.warning("Syzygy probe failed: %s", error)
            return None
        else:
            return best_move
