"""Characterization pins for src/ml (must match pre-refactor outputs identically)."""

import hashlib
import unittest

import numpy as np
import pandas as pd

from src.ml.features import build_lineup_summary, build_stint_features
from src.ml.rf import BaselineRandomForest
from src.ml.shrinkage import BayesianHyperparameters, regularize_lineups, to_prior_records


class _ConstModel:
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=np.float64)


class TestMlPins(unittest.TestCase):
    def test_feature_matrix_and_summary_pins(self) -> None:
        stints_df = pd.DataFrame(
            [
                {
                    "stint_id": "0022500001_1_h",
                    "game_id": "0022500001",
                    "lineup_player_ids": [1, 2, 3, 4, 5],
                    "opp_lineup_player_ids": [10, 11, 12, 13, 14],
                    "duration_seconds": 300.0,
                    "possessions": 10.0,
                    "points_scored": 15,
                    "points_allowed": 10,
                },
                {
                    "stint_id": "0022500001_1_a",
                    "game_id": "0022500001",
                    "lineup_player_ids": [10, 11, 12, 13, 14],
                    "opp_lineup_player_ids": [1, 2, 3, 4, 5],
                    "duration_seconds": 300.0,
                    "possessions": 10.0,
                    "points_scored": 10,
                    "points_allowed": 15,
                },
            ]
        )
        baselines = {
            1: {"drtg": 110.0, "ortg": 118.0, "usage": 25.0, "net": 8.0},
            2: {"drtg": 112.0, "ortg": 114.0, "usage": 18.0, "net": 2.0},
        }
        X, y, enriched = build_stint_features(stints_df, baselines)
        x_sha = hashlib.sha256(X.tobytes()).hexdigest()[:16]
        y_sha = hashlib.sha256(y.tobytes()).hexdigest()[:16]
        self.assertEqual(x_sha, "5c09ecd93329603d")
        self.assertEqual(y_sha, "a5c60eccfb3c3873")
        self.assertEqual(X[0].tolist(), [114.5, 96.0, -3.0, 115.1, 2.0, 1.0])

        summary = build_lineup_summary(enriched)
        self.assertEqual(
            summary["lineup_player_ids"].tolist(),
            ["[1, 2, 3, 4, 5]", "[10, 11, 12, 13, 14]"],
        )

        reg = regularize_lineups(
            _ConstModel(),
            summary,
            summary[["drtg_opp", "pace_factor", "delta_usg_on_off", "ortg_lineup", "net_lineup", "is_home"]].to_numpy(),
            BayesianHyperparameters(),
        )
        records = to_prior_records(reg)
        self.assertEqual(len(records), 2)
        self.assertIn("shrinkage_posterior_net_rating", records[0])

    def test_rf_rmse_pin(self) -> None:
        rng = np.random.RandomState(42)
        Xs = rng.randn(40, 6)
        ys = Xs[:, 0] * 5 - Xs[:, 1] * 2
        rf = BaselineRandomForest(n_estimators=10, max_depth=4, random_state=42)
        rmse = rf.train_and_evaluate(Xs, ys)
        self.assertAlmostEqual(rmse, 2.494386532, places=9)


if __name__ == "__main__":
    unittest.main()
