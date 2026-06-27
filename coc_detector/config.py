"""Configuration loading for the Clash of Clans farming bot."""

from pathlib import Path
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def _as_point_list(points):
    return [tuple(p) for p in points]


def load_config(path=DEFAULT_CONFIG_PATH):
    """Load config.yaml and return a plain dict with spawn lists as tuples."""
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    spawns = config.get("spawns", {})
    for key, points in spawns.items():
        spawns[key] = _as_point_list(points)

    return config
