"""Characterization pins for src/api (uses ASGI lifespan directly; no httpx required)."""

import asyncio
from pathlib import Path
import tempfile
import unittest

from fastapi import HTTPException
import joblib

from src.api.main import LineupRequest, create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_PRIORS = REPO_ROOT / "models" / "weights" / "bayesian_shrinkage_priors.joblib"


class _FakeRequest:
    def __init__(self, app) -> None:
        self.app = app


def _get_predict_endpoint(app):
    for route in app.routes:
        if getattr(route, "path", None) == "/api/v1/predict-lineup":
            return route.endpoint
    raise AssertionError("predict-lineup route not registered")


class TestApi(unittest.TestCase):
    def test_synthetic_priors_roundtrip(self) -> None:
        records = [
            {
                "lineup_player_ids": "[1, 2, 3, 4, 5]",
                "total_possessions": 25.0,
                "net_rating": 10.0,
                "predicted_net_rating": 2.0,
                "shrinkage_factor_b": 0.5,
                "shrinkage_posterior_net_rating": 6.0,
                "shrinkage_posterior_std_error": 8.0,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "priors.joblib"
            joblib.dump(records, path)
            app = create_app(priors_path=path)
            endpoint = _get_predict_endpoint(app)

            async def _run():
                async with app.router.lifespan_context(app):
                    resp = await endpoint(
                        LineupRequest(player_ids=["5", "1", "3", "2", "4"]),
                        _FakeRequest(app),
                    )
                    self.assertEqual(resp.lineup_id, "1,2,3,4,5")
                    self.assertEqual(resp.posterior_net_rating, 6.0)
                    with self.assertRaises(HTTPException) as ctx:
                        await endpoint(
                            LineupRequest(player_ids=["9", "8", "7", "6", "5"]),
                            _FakeRequest(app),
                        )
                    self.assertEqual(ctx.exception.status_code, 404)

            asyncio.run(_run())

    @unittest.skipUnless(REAL_PRIORS.exists(), "Local priors artifact not present")
    def test_real_priors_pin(self) -> None:
        app = create_app(priors_path=REAL_PRIORS)
        endpoint = _get_predict_endpoint(app)

        async def _run():
            async with app.router.lifespan_context(app):
                resp = await endpoint(
                    LineupRequest(player_ids=["101108", "1641738", "1642353", "1642920", "1642949"]),
                    _FakeRequest(app),
                )
                self.assertEqual(
                    resp.model_dump(),
                    {
                        "lineup_id": "101108,1641738,1642353,1642920,1642949",
                        "total_possessions": 17.0,
                        "shrinkage_factor_b": 0.8043189316140198,
                        "posterior_net_rating": -20.016688874107185,
                        "posterior_std_error": 11.505324308231163,
                    },
                )
                with self.assertRaises(HTTPException) as ctx:
                    await endpoint(
                        LineupRequest(player_ids=["101108", "201572", "1627739", "1627884", "1628381"]),
                        _FakeRequest(app),
                    )
                self.assertEqual(ctx.exception.status_code, 404)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
