from dataclasses import dataclass
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FEATURE_COLUMNS: List[str] = [
    "drtg_opp",
    "pace_factor",
    "delta_usg_on_off",
    "ortg_lineup",
    "net_lineup",
    "is_home",
]


@dataclass(frozen=True)
class FeatureConfig:
    league_avg_drtg: float = 114.5
    league_avg_ortg: float = 114.5
    league_avg_pace: float = 98.0
    seconds_per_game: float = 48 * 60
    min_stint_seconds: float = 15.0
    min_stint_possessions: float = 2.0
    pace_min: float = 60.0
    pace_max: float = 140.0


def compute_pace_factor(
    possessions: np.ndarray,
    duration_seconds: np.ndarray,
    config: Optional[FeatureConfig] = None,
) -> np.ndarray:
    cfg = config or FeatureConfig()
    poss = np.asarray(possessions, dtype=np.float64)
    dur = np.asarray(duration_seconds, dtype=np.float64)
    invalid = (dur <= 0) | (poss < 0)
    safe_duration = np.where(invalid, np.nan, dur)
    pace = (poss / safe_duration) * cfg.seconds_per_game
    pace = np.nan_to_num(pace, nan=cfg.league_avg_pace)
    return np.clip(pace, cfg.pace_min, cfg.pace_max)


def compute_environment_usage_delta(
    active_lineup: List[int],
    player_baselines: Dict[int, Dict[str, float]],
) -> float:
    active_usage_sum = sum(
        player_baselines.get(player_id, {}).get("usage", 20) for player_id in active_lineup
    )
    return float(100.0 - active_usage_sum)


def build_stint_features(
    stints_df: pd.DataFrame,
    baselines: Dict[int, Dict[str, float]],
    config: Optional[FeatureConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build (X, y, enriched_df) from filtered pbp_stints rows and player baselines."""
    cfg = config or FeatureConfig()
    if stints_df.empty:
        raise ValueError("Cannot build features from empty stint DataFrame")

    df = stints_df.copy()
    logger.info("Formulating feature space across %d validated stints", len(df))

    df["pace_factor"] = compute_pace_factor(
        df["possessions"].values,
        df["duration_seconds"].values,
        cfg,
    )
    df["delta_usg_on_off"] = df["lineup_player_ids"].apply(
        lambda ids: compute_environment_usage_delta(ids, baselines)
    )
    df["drtg_opp"] = df["opp_lineup_player_ids"].apply(
        lambda opp_ids: np.mean(
            [baselines.get(pid, {}).get("drtg", cfg.league_avg_drtg) for pid in opp_ids]
        )
    )
    df["ortg_lineup"] = df["lineup_player_ids"].apply(
        lambda ids: np.mean(
            [baselines.get(pid, {}).get("ortg", cfg.league_avg_ortg) for pid in ids]
        )
    )
    df["net_lineup"] = df["lineup_player_ids"].apply(
        lambda ids: np.mean([baselines.get(pid, {}).get("net", 0.0) for pid in ids])
    )
    df["is_home"] = df["stint_id"].astype(str).str.endswith("_h").astype(np.float64)

    safe_possessions = np.where(df["possessions"] == 0, 1.0, df["possessions"])
    df["net_rating"] = ((df["points_scored"] - df["points_allowed"]) / safe_possessions) * 100.0

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["net_rating"].to_numpy(dtype=np.float64)

    meta_cols = [
        "net_rating",
        "stint_id",
        "game_id",
        "lineup_player_ids",
        "possessions",
        "points_scored",
        "points_allowed",
    ]
    return X, y, df[FEATURE_COLUMNS + meta_cols]


def build_lineup_summary(enriched_stints_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate enriched stint rows to lineup-level rows for production priors export."""
    df = enriched_stints_df.copy()
    df["lineup_player_ids"] = df["lineup_player_ids"].apply(lambda ids: str(sorted(ids)))

    grouped = df.groupby("lineup_player_ids", as_index=False).agg(
        total_possessions=("possessions", "sum"),
        points_scored=("points_scored", "sum"),
        points_allowed=("points_allowed", "sum"),
        drtg_opp=("drtg_opp", "mean"),
        pace_factor=("pace_factor", "mean"),
        delta_usg_on_off=("delta_usg_on_off", "mean"),
        ortg_lineup=("ortg_lineup", "mean"),
        net_lineup=("net_lineup", "mean"),
        is_home=("is_home", "mean"),
    )
    safe_poss = grouped["total_possessions"].clip(lower=1.0)
    grouped["net_rating"] = (
        (grouped["points_scored"] - grouped["points_allowed"]) / safe_poss
    ) * 100.0
    return grouped[["lineup_player_ids", "total_possessions", "net_rating"] + FEATURE_COLUMNS]
