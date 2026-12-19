import math
from typing import Literal

import pytest
import torch

from src.model.chessformer import RelativeChessAttention


def _zeroed_attention(d_model: int = 1, nhead: int = 1) -> RelativeChessAttention:
    attention = RelativeChessAttention(d_model=d_model, nhead=nhead).double()
    with torch.no_grad():
        for parameter in attention.parameters():
            parameter.zero_()
    return attention


def test_relative_indices_cover_all_board_displacements() -> None:
    attention = _zeroed_attention()
    expected = torch.tensor(
        [
            [
                112 + 15 * (query_square // 8 - key_square // 8) + query_square % 8 - key_square % 8
                for key_square in range(64)
            ]
            for query_square in range(64)
        ],
        dtype=torch.long,
    )

    torch.testing.assert_close(attention.rel_indices, expected, rtol=0, atol=0)
    assert attention.rel_indices[0, 0].item() == 112
    assert attention.rel_indices[0, 63].item() == 0
    assert attention.rel_indices[63, 0].item() == 224
    assert attention.rel_indices[7, 56].item() == 14
    assert attention.rel_indices[56, 7].item() == 210
    torch.testing.assert_close(
        attention.rel_indices.diagonal(),
        torch.full((64,), 112, dtype=torch.long),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        attention.rel_indices + attention.rel_indices.T,
        torch.full((64, 64), 224, dtype=torch.long),
        rtol=0,
        atol=0,
    )


def test_uniform_attention_returns_the_exact_board_average() -> None:
    attention = _zeroed_attention()
    with torch.no_grad():
        attention.v_proj.weight.fill_(1.0)
        attention.out_proj.weight.fill_(1.0)

    inputs = torch.arange(64, dtype=torch.float64).reshape(1, 64, 1)
    expected = torch.full_like(inputs, 31.5)

    torch.testing.assert_close(attention(inputs), expected, rtol=0.0, atol=0.0)


def test_relative_values_are_averaged_by_square() -> None:
    attention = _zeroed_attention()
    with torch.no_grad():
        attention.out_proj.weight.fill_(1.0)
        attention.rel_V.weight[:, 0].copy_(torch.arange(225, dtype=torch.float64))

    inputs = torch.zeros((1, 64, 1), dtype=torch.float64)
    square_indices = torch.arange(64, dtype=torch.float64)
    expected = (15 * (square_indices // 8) + square_indices % 8 + 56).reshape(1, 64, 1)

    torch.testing.assert_close(attention(inputs), expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "score_term",
    ["content_to_position", "position_to_content", "position_to_position"],
)
def test_relative_score_terms_independently_weight_the_right_neighbor(
    score_term: Literal["content_to_position", "position_to_content", "position_to_position"],
) -> None:
    attention = _zeroed_attention()
    log_two = math.log(2.0)
    with torch.no_grad():
        attention.v_proj.weight.fill_(1.0)
        attention.out_proj.weight.fill_(1.0)
        if score_term == "content_to_position":
            attention.q_proj.bias.fill_(1.0)
            attention.rel_K.weight[111].fill_(log_two)
        elif score_term == "position_to_content":
            attention.k_proj.bias.fill_(1.0)
            attention.rel_Q.weight[111].fill_(log_two)
        else:
            attention.rel_Q.weight[111].fill_(1.0)
            attention.rel_K.weight[111].fill_(log_two)

    inputs = torch.arange(64, dtype=torch.float64).reshape(1, 64, 1)
    square_indices = torch.arange(64, dtype=torch.float64)
    expected = (2016 + square_indices + 1) / 65
    expected[7::8] = 31.5
    expected = expected.reshape(1, 64, 1)

    torch.testing.assert_close(attention(inputs), expected, rtol=1e-12, atol=1e-12)


def test_content_scores_are_scaled_by_square_root_of_head_dimension() -> None:
    attention = _zeroed_attention(d_model=2)
    with torch.no_grad():
        attention.q_proj.bias[0] = 1.0
        attention.k_proj.weight[0, 0] = math.sqrt(2.0) * math.log(2.0)
        attention.v_proj.weight[0, 0] = 1.0
        attention.out_proj.weight.copy_(torch.eye(2, dtype=torch.float64))

    inputs = torch.zeros((1, 64, 2), dtype=torch.float64)
    inputs[0, 0, 0] = 1.0
    expected = torch.zeros_like(inputs)
    expected[:, :, 0] = 2 / 65

    torch.testing.assert_close(attention(inputs), expected, rtol=1e-12, atol=1e-12)


def test_all_attention_terms_receive_finite_gradients() -> None:
    torch.manual_seed(0)
    attention = RelativeChessAttention(d_model=2, nhead=1).double()
    inputs = torch.linspace(-1.0, 1.0, 128, dtype=torch.float64).reshape(1, 64, 2)

    attention(inputs).square().sum().backward()

    for parameter in attention.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0
