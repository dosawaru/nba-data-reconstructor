"""Read and write serialized ML artifacts (features, RF weights, priors, summary CSV)."""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd


def summary_csv_path(processed_dir: Path, season: str) -> Path:
    parts = season.split("-")
    if len(parts) == 2 and len(parts[1]) == 2:
        label = f"{parts[0]}_{parts[0][:2]}{parts[1]}"
    else:
        label = season.replace("-", "_")
    return processed_dir / f"season_{label}_reconstructed_states.csv"


def save_features(X: np.ndarray, y: np.ndarray, output_dir: Path, season: str) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    x_path = output_dir / f"x_{season}.joblib"
    y_path = output_dir / f"y_{season}.joblib"
    joblib.dump(X, x_path)
    joblib.dump(y, y_path)
    return x_path, y_path


def load_features(feature_dir: Path, season: str) -> Tuple[np.ndarray, np.ndarray]:
    x_path = feature_dir / f"x_{season}.joblib"
    y_path = feature_dir / f"y_{season}.joblib"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Feature data not found for season {season} in {feature_dir}")
    return joblib.load(x_path), joblib.load(y_path)


def save_lineup_summary_csv(summary_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_path, index=False)
    return output_path


def load_lineup_summary_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Lineup summary CSV not found at {path}")
    return pd.read_csv(path)


def save_rf_model(model: Any, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


def load_rf_model(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Random forest model not found at {path}")
    return joblib.load(path)


def save_priors(records: List[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(records, output_path)
    return output_path


def load_priors(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Priors file not found at {path}")
    return joblib.load(path)
