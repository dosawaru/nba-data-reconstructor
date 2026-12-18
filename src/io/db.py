"""PostgreSQL schema, engine factory, and query helpers (no import-time connect)."""

import logging
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import Boolean, Column, Float, Integer, String, Text, UniqueConstraint, create_engine, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from src.core.season import game_id_to_season

logger = logging.getLogger(__name__)

Base = declarative_base()


class PlayByPlayEvent(Base):
    """ORM mapping for parsed play-by-play events."""

    __tablename__ = "play_by_play_events"
    __table_args__ = (
        UniqueConstraint("game_id", "eventnum", name="uq_play_by_play_game_eventnum"),
    )

    event_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    game_id = Column(String(12), nullable=False, index=True)
    eventnum = Column(Integer, nullable=False)

    eventmsgtype = Column(Integer, nullable=False, index=True)
    eventmsgactiontype = Column(Integer, nullable=False)
    period = Column(Integer, nullable=False)
    pctimestring = Column(String(10), nullable=False)

    homedescription = Column(Text, nullable=True)
    neutraldescription = Column(Text, nullable=True)
    visitordescription = Column(Text, nullable=True)
    score = Column(String(20), nullable=True)
    scoremargin = Column(String(10), nullable=True)

    player1_id = Column(Integer, nullable=True)
    player2_id = Column(Integer, nullable=True)
    player3_id = Column(Integer, nullable=True)


class PbpStint(Base):
    """Team-centric stint rows derived from play-by-play (two rows per game stint)."""

    __tablename__ = "pbp_stints"

    stint_id = Column(String(40), primary_key=True)
    game_id = Column(String(12), nullable=False, index=True)
    season = Column(String(10), nullable=False, index=True)
    team_id = Column(Integer, nullable=False, index=True)
    opp_team_id = Column(Integer, nullable=False)
    lineup_player_ids = Column(JSONB, nullable=False)
    opp_lineup_player_ids = Column(JSONB, nullable=False)
    duration_seconds = Column(Float, nullable=False)
    possessions = Column(Float, nullable=False)
    points_scored = Column(Integer, nullable=False)
    points_allowed = Column(Integer, nullable=False)
    garbage_time_flag = Column(Boolean, nullable=False, default=False)


DEDUP_SQL = """
DELETE FROM play_by_play_events a
USING play_by_play_events b
WHERE a.event_id > b.event_id
  AND a.game_id = b.game_id
  AND a.eventnum = b.eventnum
"""

UNIQUE_INDEX_SQL = """
CREATE UNIQUE INDEX IF NOT EXISTS uq_play_by_play_game_eventnum
ON play_by_play_events (game_id, eventnum)
"""


def make_engine(database_url: str, *, echo: bool = False) -> Engine:
    return create_engine(
        database_url,
        pool_size=10,
        max_overflow=10,
        pool_pre_ping=True,
        pool_recycle=300,
        echo=echo,
    )


def make_session_factory(engine: Engine) -> sessionmaker:
    return sessionmaker(bind=engine, autocommit=False, autoflush=False)


def init_schema(engine: Engine) -> int:
    """Create ORM tables, deduplicate (game_id, eventnum), and ensure unique index."""
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        result = conn.execute(text(DEDUP_SQL))
        deleted = result.rowcount if result.rowcount is not None else 0
        conn.execute(text(UNIQUE_INDEX_SQL))
    logger.info("Schema initialized; removed %d duplicate play-by-play rows", deleted)
    return deleted


def replace_game_events(engine: Engine, game_id: str, parsed_events: List[Dict[str, Any]]) -> int:
    session_factory = make_session_factory(engine)
    db: Session = session_factory()
    try:
        deleted = (
            db.query(PlayByPlayEvent)
            .filter(PlayByPlayEvent.game_id == game_id)
            .delete(synchronize_session=False)
        )
        if deleted:
            logger.info("Removed %d existing events for game %s", deleted, game_id)
        db.bulk_save_objects([PlayByPlayEvent(**event) for event in parsed_events])
        db.commit()
        return len(parsed_events)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def fetch_game_events(engine: Engine, game_id: str) -> List[Dict[str, Any]]:
    session_factory = make_session_factory(engine)
    last_error: Optional[Exception] = None
    for _ in range(2):
        db: Session = session_factory()
        try:
            records = (
                db.query(PlayByPlayEvent)
                .filter(PlayByPlayEvent.game_id == game_id)
                .order_by(PlayByPlayEvent.period.asc(), PlayByPlayEvent.eventnum.asc())
                .all()
            )
            return [
                {
                    "event_id": r.event_id,
                    "game_id": r.game_id,
                    "eventnum": r.eventnum,
                    "eventmsgtype": r.eventmsgtype,
                    "eventmsgactiontype": r.eventmsgactiontype,
                    "period": r.period,
                    "pctimestring": r.pctimestring,
                    "homedescription": r.homedescription,
                    "neutraldescription": r.neutraldescription,
                    "visitordescription": r.visitordescription,
                    "score": r.score,
                    "scoremargin": r.scoremargin,
                    "player1_id": r.player1_id,
                    "player2_id": r.player2_id,
                    "player3_id": r.player3_id,
                }
                for r in records
            ]
        except OperationalError as e:
            last_error = e
            logger.warning("DB connection dropped for %s; disposing pool and retrying", game_id)
            engine.dispose()
        finally:
            db.close()
    raise last_error  # type: ignore[misc]


def list_game_ids(engine: Engine, season: Optional[str] = None) -> List[str]:
    session_factory = make_session_factory(engine)
    db: Session = session_factory()
    try:
        rows = db.query(PlayByPlayEvent.game_id).distinct().order_by(PlayByPlayEvent.game_id).all()
        game_ids = [str(r[0]) for r in rows]
        if season is None:
            return game_ids
        return [gid for gid in game_ids if game_id_to_season(gid) == season]
    finally:
        db.close()


def replace_game_stints(engine: Engine, game_id: str, team_rows: List[Dict[str, Any]]) -> int:
    session_factory = make_session_factory(engine)
    last_error: Optional[Exception] = None
    for _ in range(2):
        db: Session = session_factory()
        try:
            deleted = (
                db.query(PbpStint)
                .filter(PbpStint.game_id == game_id)
                .delete(synchronize_session=False)
            )
            if deleted:
                logger.info("Removed %d existing stint rows for game %s", deleted, game_id)
            db.bulk_save_objects([PbpStint(**row) for row in team_rows])
            db.commit()
            return len(team_rows)
        except OperationalError as e:
            last_error = e
            logger.warning("DB write failed for %s; disposing pool and retrying", game_id)
            db.rollback()
            engine.dispose()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
    raise last_error  # type: ignore[misc]


def fetch_stints_df(
    engine: Engine,
    season: str,
    min_duration: float,
    min_possessions: float,
) -> pd.DataFrame:
    query = """
        SELECT
            stint_id,
            game_id,
            team_id,
            opp_team_id,
            lineup_player_ids,
            opp_lineup_player_ids,
            duration_seconds,
            possessions,
            points_scored,
            points_allowed,
            garbage_time_flag
        FROM pbp_stints
        WHERE season = %(season)s
          AND duration_seconds >= %(min_duration)s
          AND possessions >= %(min_possessions)s
          AND garbage_time_flag = FALSE
    """
    return pd.read_sql(
        query,
        engine,
        params={
            "season": season,
            "min_duration": min_duration,
            "min_possessions": min_possessions,
        },
    )


def fetch_home_stints_df(
    engine: Engine,
    season: str,
    game_id: Optional[str] = None,
) -> pd.DataFrame:
    query = """
        SELECT
            game_id,
            stint_id,
            lineup_player_ids AS home_lineup,
            opp_lineup_player_ids AS away_lineup,
            possessions,
            points_scored,
            points_allowed
        FROM pbp_stints
        WHERE season = %(season)s
          AND stint_id LIKE '%%_h'
    """
    params: Dict[str, Any] = {"season": season}
    if game_id:
        query += " AND game_id = %(game_id)s"
        params["game_id"] = game_id
    query += " ORDER BY game_id, stint_id"
    return pd.read_sql(query, engine, params=params)
