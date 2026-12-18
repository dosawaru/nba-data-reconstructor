from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.core.types import canonical_lineup_key
from src.io.artifacts import load_priors
from src.io.config import Settings

logger = logging.getLogger(__name__)


class LineupRequest(BaseModel):
    player_ids: List[str] = Field(
        ...,
        min_length=5,
        max_length=5,
        description="List of 5 player IDs in the starting lineup",
    )


class LineupResponse(BaseModel):
    lineup_id: str
    total_possessions: float
    shrinkage_factor_b: float
    posterior_net_rating: float
    posterior_std_error: float


def create_app(priors_path: Optional[Path] = None) -> FastAPI:
    resolved_path = priors_path or Settings.from_env(load_dotenv_file=False).priors_path

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        model_state: Dict[str, Any] = {}
        if resolved_path.exists():
            logger.info("Loading Bayesian shrinkage priors from %s", resolved_path)
            for record in load_priors(resolved_path):
                key = canonical_lineup_key(record["lineup_player_ids"])
                model_state[key] = record
            logger.info("Loaded %d Bayesian shrinkage priors", len(model_state))
        else:
            logger.warning("Bayesian shrinkage priors not found at %s", resolved_path)
        application.state.model_state = model_state
        yield
        logger.info("Shutting down Bayesian shrinkage priors")
        model_state.clear()

    application = FastAPI(lifespan=lifespan)

    @application.post("/api/v1/predict-lineup", response_model=LineupResponse)
    async def predict_lineup(request: LineupRequest, http_request: Request) -> LineupResponse:
        normalized_key = canonical_lineup_key(request.player_ids)
        record = http_request.app.state.model_state.get(normalized_key)
        if not record:
            logger.warning("Lineup topology %s not found in historical priors.", normalized_key)
            raise HTTPException(
                status_code=404,
                detail="Lineup topology not found in historical priors. Unable to execute shrinkage.",
            )
        return LineupResponse(
            lineup_id=normalized_key,
            total_possessions=record["total_possessions"],
            shrinkage_factor_b=record["shrinkage_factor_b"],
            posterior_net_rating=record["shrinkage_posterior_net_rating"],
            posterior_std_error=record["shrinkage_posterior_std_error"],
        )

    return application


app = create_app()
