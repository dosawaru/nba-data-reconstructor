from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PRIOR_EXPORT_COLUMNS = [
    "lineup_player_ids",
    "total_possessions",
    "net_rating",
    "predicted_net_rating",
    "shrinkage_factor_b",
    "shrinkage_posterior_net_rating",
    "shrinkage_posterior_std_error",
]


@dataclass(frozen=True)
class BayesianHyperparameters:
    lineup_variance: float = 11500.0
    prior_tau_variance: float = 225.0
    min_exposure_threshold: float = 10


def estimate_hyperparameters(
    df_lineups: pd.DataFrame,
    params: Optional[BayesianHyperparameters] = None,
) -> Tuple[float, float]:
    cfg = params or BayesianHyperparameters()
    qualified = df_lineups[df_lineups["total_possessions"] >= 100].copy()
    if len(qualified) < 30:
        logger.warning("Insufficient data for hyperparameter estimation; using defaults.")
        return cfg.lineup_variance, cfg.prior_tau_variance

    residuals = qualified["net_rating"] - qualified["predicted_net_rating"]
    tau_sq = float(np.var(residuals, ddof=1))
    sigma_sq = cfg.lineup_variance
    logger.info("Estimated empirical hyperparameters: sigma^2=%.1f, tau^2=%.1f", sigma_sq, tau_sq)
    return sigma_sq, tau_sq


def regularize_lineups(
    rf_model: Any,
    lineup_summary_df: pd.DataFrame,
    feature_matrix: np.ndarray,
    params: Optional[BayesianHyperparameters] = None,
) -> pd.DataFrame:
    """Compute shrinkage factor B and posterior net rating for each lineup."""
    cfg = params or BayesianHyperparameters()
    required = {"lineup_player_ids", "total_possessions", "net_rating"}
    if not required.issubset(lineup_summary_df.columns):
        missing = required - set(lineup_summary_df.columns)
        raise ValueError(f"Missing required features: {missing}")

    result_df = lineup_summary_df.copy()
    result_df["predicted_net_rating"] = rf_model.predict(feature_matrix)

    sigma_sq, tau_sq = estimate_hyperparameters(result_df, cfg)

    n = result_df["total_possessions"].to_numpy(dtype=np.float64)
    denominator = sigma_sq + (tau_sq * n)
    shrinkage_b = np.where(n < cfg.min_exposure_threshold, 1.0, sigma_sq / denominator)
    result_df["shrinkage_factor_b"] = shrinkage_b

    x_bar = result_df["net_rating"].to_numpy(dtype=np.float64)
    mu_rf = result_df["predicted_net_rating"].to_numpy(dtype=np.float64)
    result_df["shrinkage_posterior_net_rating"] = (shrinkage_b * mu_rf) + ((1 - shrinkage_b) * x_bar)

    post_var = 1 / (1 / tau_sq + n / sigma_sq)
    result_df["shrinkage_posterior_std_error"] = np.sqrt(post_var)
    logger.info("Regularized %d lineups", len(result_df))
    return result_df


def to_prior_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return df[PRIOR_EXPORT_COLUMNS].to_dict(orient="records")
