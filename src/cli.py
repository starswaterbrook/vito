import logging
import os
from pathlib import Path
from typing import TextIO

import berserk
import click
from confection import Config
from dotenv import load_dotenv

from src.benchmark import BenchmarkRunner, EngineClass
from src.core.config import DEFAULT_CONFIG_PATH, load_config
from src.core.position_codec import PositionCodec
from src.engine import BeamSearchEngine, OnePlyEngine
from src.engine.evaluator import ActionValueEvaluator
from src.engine.tablebases import TablebaseSelector
from src.lichess.bot import LichessBot
from src.lichess.settings import LichessSettings
from src.model.checkpoint import checkpoint_overrides
from src.model.chessformer import Chessformer
from src.model.train import run_training

logger = logging.getLogger("CLI")
ENGINE_CLASSES: dict[str, EngineClass] = {
    "beam": BeamSearchEngine,
    "one-ply": OnePlyEngine,
}


def configure_logging(
    stream: TextIO | None = None,
    level: str = "INFO",
) -> None:
    numeric_level = logging.getLevelNamesMapping().get(level.upper())
    if numeric_level is None:
        message = f"Unknown logging level: {level}"
        raise ValueError(message)
    logging.basicConfig(
        level=numeric_level,
        format="[%(asctime)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=stream,
        force=True,
    )


@click.group()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_CONFIG_PATH,
    show_default=True,
)
@click.pass_context
def cli(context: click.Context, config_path: Path) -> None:
    load_dotenv()
    config = load_config(config_path)
    configure_logging(level=config["logging"]["level"])
    context.obj = config


@cli.command("lichess-bot")
@click.option(
    "--checkpoint",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("vito-chessformer-11m-chessbench.ckpt"),
    show_default=True,
)
@click.option(
    "--engine",
    "engine_name",
    type=click.Choice(("beam", "one-ply"), case_sensitive=False),
    default="beam",
    show_default=True,
)
@click.pass_obj
def lichess_bot(
    config: Config,
    checkpoint: Path,
    engine_name: str,
) -> None:
    token = os.environ.get("LICHESS_TOKEN")
    if not token:
        message = "LICHESS_TOKEN is not configured"
        raise click.ClickException(message)

    settings = LichessSettings.from_config(config["lichess"])
    logger.info("Loading checkpoint %s", checkpoint)
    position_codec = PositionCodec(config["codec"])
    try:
        overrides = checkpoint_overrides(checkpoint, config)
    except (TypeError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    model = Chessformer.load_from_checkpoint(checkpoint, **overrides)  # type: ignore[arg-type]
    evaluator = ActionValueEvaluator(model, position_codec)
    tablebases = TablebaseSelector()

    try:
        engine_class = ENGINE_CLASSES[engine_name.lower()]
        engine = engine_class(evaluator, tablebases)

        session = berserk.TokenSession(token)
        client = berserk.Client(session=session)
        bot = LichessBot(engine, client, settings)
        bot.run()
    finally:
        tablebases.close()


@cli.command("benchmark")
@click.option(
    "--engine",
    "engine_name",
    type=click.Choice(tuple(ENGINE_CLASSES), case_sensitive=False),
    required=True,
)
@click.option(
    "--checkpoint-a",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--checkpoint-b",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option("--games", type=click.IntRange(min=2), required=True)
@click.pass_obj
def benchmark(
    config: Config,
    engine_name: str,
    checkpoint_a: Path,
    checkpoint_b: Path,
    games: int,
) -> None:
    if games % 2:
        message = "Benchmark game count must be even"
        raise click.ClickException(message)

    tablebases = TablebaseSelector()
    try:
        runner = BenchmarkRunner(
            config,
            ENGINE_CLASSES[engine_name.lower()],
            checkpoint_a,
            checkpoint_b,
            tablebases,
        )
        runner.run(games)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    finally:
        tablebases.close()


@cli.command("train")
@click.option("--bag-pattern", required=True)
@click.option(
    "--resume-checkpoint",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
)
@click.pass_obj
def train(
    config: Config,
    bag_pattern: str,
    resume_checkpoint: Path | None,
) -> None:
    run_training(config, bag_pattern, resume_checkpoint)


if __name__ == "__main__":
    cli()
