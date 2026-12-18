"""Explicit runtime configuration with no import-time side effects."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    database_url: Optional[str]
    data_dir: Path
    models_dir: Path
    pbp_cache_path: Path

    @property
    def boxscore_cache_dir(self) -> Path:
        return self.data_dir / "cache" / "boxscore"

    @property
    def player_baselines_cache_dir(self) -> Path:
        return self.data_dir / "cache" / "player_baselines"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def missed_games_path(self) -> Path:
        return self.processed_dir / "missed_stint_games.txt"

    @property
    def weights_dir(self) -> Path:
        return self.models_dir / "weights"

    @property
    def rf_model_path(self) -> Path:
        return self.weights_dir / "baseline_rf_model.joblib"

    @property
    def priors_path(self) -> Path:
        return self.weights_dir / "bayesian_shrinkage_priors.joblib"

    def require_database_url(self) -> str:
        if not self.database_url:
            raise RuntimeError("DATABASE_URL is not set in environment.")
        return self.database_url

    @classmethod
    def from_env(
        cls,
        root: Optional[Path] = None,
        *,
        load_dotenv_file: bool = True,
    ) -> "Settings":
        base = (root or Path.cwd()).resolve()
        if load_dotenv_file:
            load_dotenv(base / ".env")
        return cls(
            database_url=os.getenv("DATABASE_URL"),
            data_dir=base / "data",
            models_dir=base / "models",
            pbp_cache_path=base / "nba_pbp_cache",
        )
