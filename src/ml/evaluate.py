import ast
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.types import canonical_lineup_key


@dataclass
class EvaluationConfig:
    home_court_advantage: float = 2.45


@dataclass
class EvaluationReport:
    total_games_evaluated: int
    mean_absolute_error: float
    root_mean_square_error: float
    within_3_points_pct: float
    within_5_points_pct: float
    prior_hit_rate_pct: float


def build_priors_map(raw_priors: List[Dict[str, Any]]) -> Tuple[Dict[str, float], float]:
    priors_map = {
        canonical_lineup_key(item["lineup_player_ids"]): float(
            item["shrinkage_posterior_net_rating"]
        )
        for item in raw_priors
    }
    default_prior = float(np.mean(list(priors_map.values()))) if priors_map else 0.0
    return priors_map, default_prior


def project_game_stints(
    game_stints: pd.DataFrame,
    priors_map: Dict[str, float],
    default_prior: float,
    home_court_advantage: float,
) -> Tuple[float, float, float, int, int]:
    """Return (projected_margin, actual_margin, total_possessions, prior_hits, prior_lookups)."""
    proj = 0.0
    actual = 0.0
    total_poss = 0.0
    hits = 0
    lookups = 0

    for _, row in game_stints.iterrows():
        hk = canonical_lineup_key(row["home_lineup"])
        ak = canonical_lineup_key(row["away_lineup"])
        h_prior = priors_map.get(hk, default_prior)
        a_prior = priors_map.get(ak, default_prior)
        hits += int(hk in priors_map) + int(ak in priors_map)
        lookups += 2

        poss = float(row["possessions"])
        proj += (h_prior - a_prior) * (poss / 100.0)
        actual += float(row["points_scored"] - row["points_allowed"])
        total_poss += poss

    proj += home_court_advantage * (total_poss / 100.0)
    return proj, actual, total_poss, hits, lookups


def evaluate_season(
    stints_df: pd.DataFrame,
    priors_map: Dict[str, float],
    default_prior: float,
    config: Optional[EvaluationConfig] = None,
) -> EvaluationReport:
    if stints_df.empty:
        raise ValueError("No stints found for evaluation")

    cfg = config or EvaluationConfig()
    projected: List[float] = []
    actuals: List[float] = []
    prior_hits = 0
    prior_lookups = 0

    grouped = stints_df.groupby("game_id")
    for _, game_stints in grouped:
        proj, actual, _, hits, lookups = project_game_stints(
            game_stints, priors_map, default_prior, cfg.home_court_advantage
        )
        projected.append(proj)
        actuals.append(actual)
        prior_hits += hits
        prior_lookups += lookups

    errors = np.abs(np.array(projected) - np.array(actuals))
    return EvaluationReport(
        total_games_evaluated=len(grouped),
        mean_absolute_error=round(float(np.mean(errors)), 2),
        root_mean_square_error=round(float(np.sqrt(np.mean(errors ** 2))), 2),
        within_3_points_pct=round(float(np.mean(errors <= 3.0)) * 100, 2),
        within_5_points_pct=round(float(np.mean(errors <= 5.0)) * 100, 2),
        prior_hit_rate_pct=round((prior_hits / prior_lookups * 100.0) if prior_lookups else 0.0, 2),
    )


def as_id_list(ids: Any) -> List[int]:
    if isinstance(ids, list):
        return [int(x) for x in ids]
    if isinstance(ids, str):
        try:
            parsed = ast.literal_eval(ids)
            if isinstance(parsed, (list, tuple)):
                return [int(x) for x in parsed]
        except (ValueError, SyntaxError):
            pass
        cleaned = ids.strip().strip("[]")
        return [int(x.strip()) for x in cleaned.split(",") if x.strip()]
    return [int(x) for x in ids]
