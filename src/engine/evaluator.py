from collections.abc import Sequence

import chess
import numpy as np
import torch
from torch import nn

from src.core.position_codec import PositionCodec
from src.core.types import Float32Array


class ActionValueEvaluator:
    def __init__(
        self,
        model: nn.Module,
        position_codec: PositionCodec,
        *,
        device: torch.device | str | None = None,
        batch_size: int = 256,
    ) -> None:
        if batch_size <= 0:
            message = "batch_size must be greater than zero"
            raise ValueError(message)

        self.model = model
        self.position_codec = position_codec
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = batch_size
        self.model.to(self.device)
        self.model.eval()

    def score_moves(
        self,
        positions: Sequence[tuple[chess.Board, Sequence[chess.Move]]],
    ) -> list[Float32Array]:
        features: list[Float32Array] = []
        move_ids: list[int] = []
        lengths: list[int] = []

        for board, moves in positions:
            lengths.append(len(moves))
            if not moves:
                continue
            position = self.position_codec.encode(board)
            features.extend(position for _ in moves)
            move_ids.extend(self.position_codec.uci_to_index(move.uci()) for move in moves)

        if not move_ids:
            return [np.empty(0, dtype=np.float32) for _ in positions]

        feature_tensor = torch.from_numpy(np.stack(features)).to(self.device)
        move_tensor = torch.tensor(move_ids, device=self.device, dtype=torch.long)
        values: list[torch.Tensor] = []

        with torch.inference_mode():
            for start in range(0, len(move_ids), self.batch_size):
                stop = min(start + self.batch_size, len(move_ids))
                logits = self.model(feature_tensor[start:stop], move_tensor[start:stop])
                probabilities = torch.softmax(logits, dim=-1)
                buckets = torch.linspace(
                    0.0,
                    1.0,
                    logits.shape[-1],
                    device=self.device,
                    dtype=probabilities.dtype,
                )
                values.append(probabilities @ buckets)

        flat_values: Float32Array = torch.cat(values).float().cpu().numpy()
        result: list[Float32Array] = []
        start = 0
        for length in lengths:
            stop = start + length
            result.append(flat_values[start:stop])
            start = stop
        return result
