from pathlib import Path
from typing import Final

from confection import Config

DEFAULT_CONFIG_PATH: Final = Path("config.cfg")


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    return Config().from_disk(path)
