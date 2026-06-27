"""Persistence for cumulative bot stats across runs."""

import json
from datetime import datetime
from pathlib import Path

DEFAULT_STATS_PATH = Path(__file__).resolve().parent / "stats.json"

MAX_HISTORY = 500


def _empty_stats():
    return {
        "cycles": 0,
        "earned_gold_total": 0,
        "earned_elixir_total": 0,
        "earned_dark_elixir_total": 0,
        "history": [],
    }


def load_stats(path=DEFAULT_STATS_PATH):
    """Load cumulative stats from disk, or return a fresh empty record."""
    path = Path(path)
    if not path.exists():
        return _empty_stats()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return _empty_stats()

    stats = _empty_stats()
    stats.update(data)
    return stats


def save_stats(stats, path=DEFAULT_STATS_PATH):
    """Atomically write stats to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    tmp_path.replace(path)


def record_cycle(stats, gold, elixir, dark, destroyed_percent=None):
    """Update cumulative totals and append a history entry for one cycle."""
    stats["cycles"] += 1
    stats["earned_gold_total"] += gold
    stats["earned_elixir_total"] += elixir
    stats["earned_dark_elixir_total"] += dark
    stats["history"].append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gold": gold,
        "elixir": elixir,
        "dark_elixir": dark,
        "destroyed_percent": destroyed_percent,
    })
    stats["history"] = stats["history"][-MAX_HISTORY:]
    return stats
