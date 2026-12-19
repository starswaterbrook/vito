from typing import override

import pytorch_lightning as pl
import torch
from torch import nn, optim
from torch.nn import functional as F


class RelativeChessAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.num_rel_positions = 225
        self.rel_Q = nn.Embedding(self.num_rel_positions, self.head_dim)
        self.rel_K = nn.Embedding(self.num_rel_positions, self.head_dim)
        self.rel_V = nn.Embedding(self.num_rel_positions, self.head_dim)

        self.register_buffer("rel_indices", self._get_relative_indices())

    def _get_relative_indices(self) -> torch.Tensor:
        coords = torch.cartesian_prod(torch.arange(8), torch.arange(8))
        diff = coords.unsqueeze(1) - coords.unsqueeze(0) + 7
        return diff[:, :, 0] * 15 + diff[:, :, 1]

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.size()

        q = self.q_proj(x).view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)

        a_q = self.rel_Q(self.rel_indices)
        a_k = self.rel_K(self.rel_indices)
        a_v = self.rel_V(self.rel_indices)

        term1 = torch.matmul(q, k.transpose(-2, -1))
        term2 = torch.einsum("b h i d, i j d -> b h i j", q, a_k)
        term3 = torch.einsum("i j d, b h j d -> b h i j", a_q, k)
        term4 = torch.einsum("i j d, i j d -> i j", a_q, a_k)

        scores = (term1 + term2 + term3 + term4) / (self.head_dim**0.5)
        attn_weights = F.softmax(scores, dim=-1)

        content_v = torch.matmul(attn_weights, v)
        rel_v = torch.einsum("b h i j, i j d -> b h i d", attn_weights, a_v)
        out = content_v + rel_v
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(out)


class ChessformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RelativeChessAttention(d_model, nhead)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class ValueBinHead(nn.Module):
    def __init__(self, d_model: int, num_bins: int) -> None:
        super().__init__()
        self.hidden_dim = d_model * 2
        self.net = nn.Sequential(
            nn.Linear(d_model, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, num_bins),
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pooled = x.mean(dim=1)
        return self.net(x_pooled)


class Chessformer(pl.LightningModule):
    def __init__(  # noqa: PLR0913
        self,
        input_dim: int,
        move_vocab_size: int,
        num_value_bins: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        loss_sigma: float,
        learning_rate: float,
        optimizer_beta1: float,
        optimizer_beta2: float,
        optimizer_epsilon: float,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            message = "d_model must be divisible by nhead"
            raise ValueError(message)
        self.save_hyperparameters()
        self.loss_sigma = loss_sigma
        self.learning_rate = learning_rate
        self.optimizer_betas = (optimizer_beta1, optimizer_beta2)
        self.optimizer_epsilon = optimizer_epsilon

        self.input_projection = nn.Linear(input_dim, d_model)
        self.move_embedding = nn.Embedding(move_vocab_size, d_model)
        self.layers = nn.ModuleList(
            [ChessformerEncoderLayer(d_model, nhead, dim_feedforward) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.value_bin_head = ValueBinHead(d_model, num_value_bins)

    @override
    def forward(
        self,
        board_features: torch.Tensor,
        move_ids: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_projection(board_features)
        m = self.move_embedding(move_ids)
        m = m.unsqueeze(1)
        x = x + m
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        return self.value_bin_head(x)

    @override
    def training_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        _batch_idx: int,
    ) -> torch.Tensor:
        board_features, move_ids, target_values = batch
        logits = self(board_features, move_ids)
        num_bins = logits.size(-1)
        target_values = target_values.to(logits.dtype).clamp(0.0, 1.0).view(-1, 1)
        bin_centers = torch.linspace(
            0.0,
            1.0,
            num_bins,
            device=logits.device,
            dtype=logits.dtype,
        ).unsqueeze(0)

        squared_distances = (bin_centers - target_values) ** 2
        gaussian_weights = torch.exp(-squared_distances / (2 * self.loss_sigma**2))
        target_probs = gaussian_weights / gaussian_weights.sum(dim=1, keepdim=True)

        log_probs = F.log_softmax(logits.float(), dim=-1)
        loss = -(target_probs.float() * log_probs).sum(dim=1).mean()

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    @override
    def configure_optimizers(self) -> optim.Optimizer:
        return optim.NAdam(
            self.parameters(),
            lr=self.learning_rate,
            betas=self.optimizer_betas,
            eps=self.optimizer_epsilon,
        )
