import hashlib
import json

import chess
import pytest

from src.core.config import load_config
from src.core.position_codec import PositionCodec


def _default_codec() -> PositionCodec:
    return PositionCodec(load_config()["codec"])


def test_vocabulary_remains_checkpoint_compatible() -> None:
    codec = _default_codec()
    payload = json.dumps(codec.moves, separators=(",", ":"), ensure_ascii=True)
    vocabulary_hash = hashlib.sha256(
        payload.encode("ascii"),
        usedforsecurity=False,
    ).hexdigest()

    assert len(codec.moves) == 1968
    assert vocabulary_hash == "c93e59340f675f1ea636b3bf95643cba75550d7489bad0c9a17ec819ca9cd691"
    anchors: dict[int, str] = {
        0: "a1a2",
        1791: "h8h7",
        1792: "a7a8q",
        1796: "a2a1q",
        1800: "a7b8q",
        1967: "h2h1n",
    }
    for index, move in anchors.items():
        assert codec.moves[index] == move
        assert codec.uci_to_index(move) == index


def test_all_moves_round_trip() -> None:
    codec = _default_codec()

    for index, move in enumerate(codec.moves):
        assert codec.uci_to_index(move) == index
        assert codec.vector_to_uci(codec.uci_to_vector(move)) == move


def test_vocabulary_uses_custom_settings() -> None:
    settings = dict(load_config()["codec"])
    settings.update(
        files="ABCDEFGH",
        ranks="87654321",
        white_pawn_promotion_rank=0,
        white_pawn_promotion_target_rank=1,
        black_pawn_promotion_rank=7,
        black_pawn_promotion_target_rank=6,
        max_file_delta_for_pawn_promotion=0,
    )

    codec = PositionCodec(settings)

    assert codec.moves[0] == "A8A7"
    assert codec.moves[1792] == "A8A7q"
    assert codec.moves[1796] == "A1A2q"
    assert codec.moves[-1] == "H1H2n"
    assert len(codec.moves) == 1856


@pytest.mark.parametrize(
    ("fen", "expected_hash"),
    [
        (
            chess.STARTING_FEN,
            "e1029149a72fd142e40180595f7eb3970227e4f434bc41c6f3a554fd9c50d51c",
        ),
        (
            "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 7 2",
            "04cb5c1c735915765d06872c645bb30861874a97a2627f95dbf352f561435581",
        ),
    ],
)
def test_board_encoding_remains_unchanged(fen: str, expected_hash: str) -> None:
    encoded = _default_codec().encode(chess.Board(fen))
    actual_hash = hashlib.sha256(encoded.tobytes(), usedforsecurity=False).hexdigest()

    assert actual_hash == expected_hash
