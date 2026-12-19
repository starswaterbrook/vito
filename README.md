# Vito Chessformer

Vito is a PyTorch chess engine trained on Stockfish move evaluations from a
small subset of [ChessBench](https://github.com/google-deepmind/searchless_chess).
Fast batched inference and a shallow beam search make it competitive at short
time controls without relying on deep calculation, it can struggle in difficult
positions.

This repository is an old snapshot of the private repository
used to train this model. Contains the model architecture, training scripts, and a Lichess bot interface.

See [vit-5 on Lichess](https://lichess.org/@/vit-5) for games played by the bot.
Its ratings have been around **2100 in bullet** and **2000 in both blitz and rapid** vs other Lichess bots.

## Setup

Run these commands from the repository root with Python 3.12. The pinned
requirements include Linux CUDA packages.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.cli --help
```

## Play on Lichess

Check [GitHub Releases](https://github.com/starswaterbrook/vito/releases)
for `vito-chessformer-11m-chessbench.ckpt`. No training data is needed to run the bot with an existing checkpoint.

If you don't already have a `.env` file, copy [`.env.example`](.env.example)
to `.env`. Set `LICHESS_TOKEN` to an API token for your Lichess bot account.

Pass the path to your downloaded checkpoint (or to `checkpoints/last.ckpt` if
using your own). Only load checkpoints from sources you trust.

```bash
python -m src.cli lichess-bot --checkpoint ./vito-chessformer-11m-chessbench.ckpt
```

The bot defaults to beam search and accepts 1+0 and 1+1 challenges. Use
`--engine one-ply` to pick moves without beam search. Tablebases are optional;
set `TABLEBASES_PATH` to a directory containing `gaviota/` and `syzygy/` if you
have them.

## Model architecture

Vito Chessformer is a 10.9-million-parameter
transformer that scores one candidate move at a time.

| Stage | Design |
| --- | --- |
| Board encoding | 64 square tokens with 18 features each: piece occupancy, en passant, castling rights, and the halfmove clock. Black-to-move boards are mirrored so the side to move uses the same feature channels. |
| Move conditioning | Project each square token to 384 dimensions and add the same learned embedding for the candidate move to all 64 tokens. The vocabulary contains 1,968 UCI moves. |
| Encoder | 12 pre-norm transformer layers, each with 12 attention heads and a `384 -> 256 -> 384` GELU feed-forward block. Attention learns relative positions from the rank and file offsets between squares. |
| Value head | Mean-pool the square tokens, then use a `384 -> 768 -> 128` head to predict logits over 128 action-value bins from 0 to 1. |

Training turns each ChessBench score into a Gaussian soft target over the bins
and minimizes cross-entropy. At inference, the engine scores legal moves in
batches and takes the probability-weighted average of the bins for each move.
These scores guide beam search.

## Train a model

Start with [one ChessBench action-value shard](https://storage.googleapis.com/searchless_chess/data/train/action_value-00000-of-02148_data.bag)
(~1.2 GB) and save it under `data/train/`. Copy [`.env.example`](.env.example)
to `.env` if needed and set `WANDB_API_KEY`. By default, training logs to
Weights & Biases and saves checkpoints both there and under `checkpoints/`.

```bash
python -m src.cli train --bag-pattern data/train/action_value-00000-of-02148_data.bag
```

For a larger run, `bash scripts/download_dataset.sh` downloads 520 shards
(plan for hundreds of GB). Pass `--bag-pattern 'data/train/action_value@520_data.bag'`
to use them. Training settings are in [`config.cfg`](config.cfg); use
`--resume-checkpoint checkpoints/last.ckpt` to resume a run.

## Compare checkpoints

```bash
python -m src.cli benchmark --engine beam \
  --checkpoint-a checkpoints/model-a.ckpt \
  --checkpoint-b checkpoints/model-b.ckpt --games 20
```

Use two checkpoints with the same architecture and an even game count. Each
opening is played twice with colors swapped. The command reports match results
and an estimated Elo difference, and writes the games to `benchmark.pgn`.

## Development

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
mypy src
python -m pytest
```

The tests don't require pretrained weights, ChessBench, or a Lichess token.

## License

Code: [MIT](LICENSE). Weights: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
(credit Vito Chessformer). [ChessBench terms](https://github.com/google-deepmind/searchless_chess#license-and-disclaimer)
apply to the training data.
