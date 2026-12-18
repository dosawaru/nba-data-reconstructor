"""Canonical lineup identity shared by priors, backtest, and API."""

from typing import NewType

LineupKey = NewType("LineupKey", str)


def canonical_lineup_key(ids) -> LineupKey:
    """Normalize player-id lists/strings to a sorted comma-separated key."""
    if isinstance(ids, str):
        cleaned = ids.strip().strip("[]")
        if not cleaned:
            return LineupKey("")
        parts = [int(x.strip().strip("'\"")) for x in cleaned.split(",") if x.strip()]
        return LineupKey(",".join(str(x) for x in sorted(parts)))
    try:
        return LineupKey(",".join(str(int(x)) for x in sorted(ids)))
    except TypeError:
        return LineupKey(str(ids))
