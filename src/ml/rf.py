import logging
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class BaselineRandomForest:
    """Random Forest regressor predicting stint-level net rating per 100 possessions."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: Optional[int] = 10,
        random_state: int = 42,
    ) -> None:
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self.rmse: Optional[float] = None

    def train_and_evaluate(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> float:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        logger.info("Training RF on %d train / %d test samples", len(X_train), len(X_test))
        self.model.fit(X_train, y_train)
        predictions = self.model.predict(X_test)
        self.rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        logger.info("RMSE: %.3f", self.rmse)
        return self.rmse
