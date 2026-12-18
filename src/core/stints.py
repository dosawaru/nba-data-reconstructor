import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.core.season import game_id_to_season

logger = logging.getLogger(__name__)

_REBOUND_COUNTS = re.compile(r"\(off:\s*(\d+)\s*def:\s*(\d+)\)", re.IGNORECASE)
_PRIMARY_HINTS = {
    1: ("pts", "3pt", "layup", "dunk", "jump shot", "hook", "floater", "fadeaway"),
    2: ("miss",),
    3: ("free throw",),
    4: ("rebound",),
    5: ("turnover",),
    6: ("foul",),
}


@dataclass
class StintAccumulator:
    """Accumulate stats for a continuous period and lineup-pair interval."""

    game_id: str
    period: int
    home_lineup: Tuple[int, ...]
    away_lineup: Tuple[int, ...]
    start_clock: str
    start_seconds: float
    end_clock: str = ""
    end_seconds: float = 0.0
    start_score_margin: Optional[float] = None

    home_pts: int = 0
    home_fga: int = 0
    home_fgm: int = 0
    home_fg3a: int = 0
    home_fg3m: int = 0
    home_fta: int = 0
    home_ftm: int = 0
    home_oreb: int = 0
    home_dreb: int = 0
    home_tov: int = 0
    home_pf: int = 0

    away_pts: int = 0
    away_fga: int = 0
    away_fgm: int = 0
    away_fg3a: int = 0
    away_fg3m: int = 0
    away_fta: int = 0
    away_ftm: int = 0
    away_oreb: int = 0
    away_dreb: int = 0
    away_tov: int = 0
    away_pf: int = 0

    events: List[Dict[str, Any]] = field(default_factory=list)

    def generate_stint_id(self) -> str:
        unique_id = (
            f"{self.game_id}-{self.period}-{self.start_seconds}-{self.end_seconds}"
            f"{'_'.join(map(str, self.home_lineup))}-{'_'.join(map(str, self.away_lineup))}"
        )
        return hashlib.sha256(unique_id.encode("utf-8")).hexdigest()[:16]

    def to_record(self) -> Dict[str, Any]:
        duration = max(0.0, self.start_seconds - self.end_seconds)
        home_possessions = self.home_fga + (0.44 * self.home_fta) - self.home_oreb + self.home_tov
        away_possessions = self.away_fga + (0.44 * self.away_fta) - self.away_oreb + self.away_tov

        return {
            "stint_id": self.generate_stint_id(),
            "game_id": self.game_id,
            "period": self.period,
            "start_clock": self.start_clock,
            "end_clock": self.end_clock,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "duration": round(duration, 2),
            "home_lineup": list(self.home_lineup),
            "away_lineup": list(self.away_lineup),
            "start_score_margin": float(self.start_score_margin or 0.0),
            "home_possessions": round(home_possessions),
            "away_possessions": round(away_possessions),
            "home_pts": self.home_pts,
            "away_pts": self.away_pts,
            "home_fgm": self.home_fgm,
            "away_fgm": self.away_fgm,
            "home_fga": self.home_fga,
            "away_fga": self.away_fga,
            "home_ftm": self.home_ftm,
            "away_ftm": self.away_ftm,
            "home_fta": self.home_fta,
            "away_fta": self.away_fta,
            "home_fg3m": self.home_fg3m,
            "away_fg3m": self.away_fg3m,
            "home_fg3a": self.home_fg3a,
            "away_fg3a": self.away_fg3a,
            "home_oreb": self.home_oreb,
            "away_oreb": self.away_oreb,
            "home_dreb": self.home_dreb,
            "away_dreb": self.away_dreb,
            "home_tov": self.home_tov,
            "away_tov": self.away_tov,
            "home_pf": self.home_pf,
            "away_pf": self.away_pf,
            "event_count": len(self.events),
        }


class StintAggregator:
    """Aggregate state-annotated events into discrete game-centric stints."""

    def __init__(self) -> None:
        self._last_miss_team: Optional[str] = None
        self._reb_counts: Dict[int, Tuple[int, int]] = {}

    @staticmethod
    def clock_to_seconds(clock: str) -> float:
        if not clock or ":" not in clock:
            return 0.0
        try:
            parts = clock.strip().split(":")
            minutes = int(parts[0])
            seconds = int(parts[1])
            return minutes * 60 + seconds
        except ValueError:
            return 0.0

    def aggregate_stints(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not events:
            return []

        self._last_miss_team = None
        self._reb_counts = {}
        stints: List[Dict[str, Any]] = []
        current_stint: Optional[StintAccumulator] = None

        for event in events:
            game_id = int(event.get("game_id"))
            period = int(event.get("period", 0))
            clock = str(event.get("pctimestring") or event.get("pctime_string") or "")
            seconds = self.clock_to_seconds(clock)

            home_lineup = tuple(sorted(event.get("home_lineup") or []))
            away_lineup = tuple(sorted(event.get("away_lineup") or []))

            if len(home_lineup) != 5 or len(away_lineup) != 5:
                logger.warning(
                    f"Invalid lineup in event {event.get('event_id')}: Home={home_lineup}, Away={away_lineup}"
                )
                continue

            is_boundary_event = (
                current_stint is None
                or current_stint.period != period
                or current_stint.home_lineup != home_lineup
                or current_stint.away_lineup != away_lineup
            )

            if is_boundary_event:
                if current_stint is not None:
                    if current_stint.period != period:
                        current_stint.end_clock = "0:00"
                        current_stint.end_seconds = 0.0
                    else:
                        current_stint.end_clock = clock
                        current_stint.end_seconds = seconds
                    stints.append(current_stint.to_record())

                current_stint = StintAccumulator(
                    game_id=game_id,
                    period=period,
                    home_lineup=home_lineup,
                    away_lineup=away_lineup,
                    start_clock=clock,
                    start_seconds=seconds,
                )

            self._accumulate_event(current_stint, event)

        if current_stint is not None:
            current_stint.end_clock = "0:00"
            current_stint.end_seconds = 0.0
            stints.append(current_stint.to_record())

        logger.info(f"Aggregated {len(stints)} stints for game {game_id}")
        return stints

    @staticmethod
    def _parse_score_margin(raw: Any) -> Optional[float]:
        if raw is None:
            return None
        text = str(raw).strip()
        if not text or text.upper() == "TIE":
            return 0.0
        try:
            return float(text)
        except ValueError:
            return None

    def _accumulate_event(self, acc: StintAccumulator, event: Dict[str, Any]) -> None:
        acc.events.append(event)
        if acc.start_score_margin is None:
            parsed = self._parse_score_margin(event.get("scoremargin"))
            if parsed is not None:
                acc.start_score_margin = parsed

        msg_type = int(event.get("eventmsgtype") or event.get("event_type") or 0)
        player_id = event.get("player1_id") or event.get("player_id")
        side, desc = self._action_side(event, acc)
        is_home_event = side == "home"

        if msg_type == 1:
            self._last_miss_team = None
            is_three = "3pt" in desc or "3-pt" in desc
            pts = 3 if is_three else 2
            if is_home_event:
                acc.home_pts += pts
                acc.home_fga += 1
                acc.home_fgm += 1
                if is_three:
                    acc.home_fg3a += 1
                    acc.home_fg3m += 1
            else:
                acc.away_pts += pts
                acc.away_fga += 1
                acc.away_fgm += 1
                if is_three:
                    acc.away_fg3a += 1
                    acc.away_fg3m += 1

        elif msg_type == 2:
            self._last_miss_team = "home" if is_home_event else "away"
            is_three = "3pt" in desc or "3-pt" in desc
            if is_home_event:
                acc.home_fga += 1
                if is_three:
                    acc.home_fg3a += 1
            else:
                acc.away_fga += 1
                if is_three:
                    acc.away_fg3a += 1

        elif msg_type == 3:
            is_made = "miss" not in desc
            if is_made:
                self._last_miss_team = None
            else:
                self._last_miss_team = "home" if is_home_event else "away"
            if is_home_event:
                acc.home_fta += 1
                if is_made:
                    acc.home_ftm += 1
                    acc.home_pts += 1
            else:
                acc.away_fta += 1
                if is_made:
                    acc.away_ftm += 1
                    acc.away_pts += 1

        elif msg_type == 4:
            is_offensive = self._is_offensive_rebound(desc, is_home_event, player_id)
            if is_home_event:
                if is_offensive:
                    acc.home_oreb += 1
                else:
                    acc.home_dreb += 1
            else:
                if is_offensive:
                    acc.away_oreb += 1
                else:
                    acc.away_dreb += 1

        elif msg_type == 5:
            if is_home_event:
                acc.home_tov += 1
            else:
                acc.away_tov += 1

        elif msg_type == 6:
            if is_home_event:
                acc.home_pf += 1
            else:
                acc.away_pf += 1

    def _action_side(
        self, event: Dict[str, Any], acc: StintAccumulator
    ) -> Tuple[Optional[str], str]:
        home_desc = event.get("homedescription") or event.get("home_description") or ""
        away_desc = event.get("visitordescription") or event.get("away_description") or ""
        player_id = event.get("player1_id") or event.get("player_id")
        msg_type = int(event.get("eventmsgtype") or event.get("event_type") or 0)
        home_l = home_desc.lower()
        away_l = away_desc.lower()

        if home_l and away_l:
            side = self._primary_side(msg_type, home_l, away_l)
            if side == "home":
                return "home", home_l
            if side == "away":
                return "away", away_l

        if home_l and not away_l:
            return "home", home_l
        if away_l and not home_l:
            return "away", away_l

        if player_id:
            in_home = player_id in acc.home_lineup
            in_away = player_id in acc.away_lineup
            if in_home and not in_away:
                return "home", home_l or away_l
            if in_away and not in_home:
                return "away", home_l or away_l
        return None, home_l or away_l

    @staticmethod
    def _primary_side(msg_type: int, home_l: str, away_l: str) -> Optional[str]:
        hints = _PRIMARY_HINTS.get(msg_type, ())
        home_match = any(hint in home_l for hint in hints)
        away_match = any(hint in away_l for hint in hints)
        if home_match and not away_match:
            return "home"
        if away_match and not home_match:
            return "away"
        return None

    def _off_def_delta(self, desc: str, player_id: Any) -> Optional[bool]:
        match = _REBOUND_COUNTS.search(desc)
        if not match or not player_id:
            return None
        try:
            pid = int(player_id)
        except (TypeError, ValueError):
            return None
        off_n, def_n = int(match.group(1)), int(match.group(2))
        prev_off, prev_def = self._reb_counts.get(pid, (0, 0))
        self._reb_counts[pid] = (off_n, def_n)
        if off_n > prev_off:
            return True
        if def_n > prev_def:
            return False
        return None

    def _is_offensive_rebound(self, desc: str, is_home_event: bool, player_id: Any) -> bool:
        count_signal = self._off_def_delta(desc, player_id)

        if self._last_miss_team is not None:
            rebound_team = "home" if is_home_event else "away"
            is_offensive = rebound_team == self._last_miss_team
            self._last_miss_team = None
            return is_offensive

        if "offensive rebound" in desc:
            return True
        if "defensive rebound" in desc:
            return False
        if count_signal is not None:
            return count_signal
        return False


def is_garbage_time(period: int, start_seconds: float, abs_margin: float) -> bool:
    """Q4/OT garbage: |margin| >= 20 with <= 6:00 left, or |margin| >= 25 with <= 3:00 left."""
    if period < 4:
        return False
    if abs_margin >= 25 and start_seconds <= 180.0:
        return True
    if abs_margin >= 20 and start_seconds <= 360.0:
        return True
    return False


def game_stint_to_team_rows(
    stint: Dict[str, Any],
    home_team_id: int,
    away_team_id: int,
    season: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Expand one game-centric stint record into home and away team-centric rows."""
    game_id = str(stint["game_id"]).zfill(10)
    resolved_season = season or game_id_to_season(game_id)
    base_id = str(stint["stint_id"])
    duration = float(stint["duration"])
    period = int(stint.get("period") or 0)
    start_seconds = float(stint.get("start_seconds") or 0.0)
    start_margin = float(stint.get("start_score_margin") or 0.0)
    garbage = is_garbage_time(period, start_seconds, abs(start_margin))

    home_row = {
        "stint_id": f"{base_id}_h",
        "game_id": game_id,
        "season": resolved_season,
        "team_id": home_team_id,
        "opp_team_id": away_team_id,
        "lineup_player_ids": list(stint["home_lineup"]),
        "opp_lineup_player_ids": list(stint["away_lineup"]),
        "duration_seconds": duration,
        "possessions": float(stint["home_possessions"]),
        "points_scored": int(stint["home_pts"]),
        "points_allowed": int(stint["away_pts"]),
        "garbage_time_flag": garbage,
    }
    away_row = {
        "stint_id": f"{base_id}_a",
        "game_id": game_id,
        "season": resolved_season,
        "team_id": away_team_id,
        "opp_team_id": home_team_id,
        "lineup_player_ids": list(stint["away_lineup"]),
        "opp_lineup_player_ids": list(stint["home_lineup"]),
        "duration_seconds": duration,
        "possessions": float(stint["away_possessions"]),
        "points_scored": int(stint["away_pts"]),
        "points_allowed": int(stint["home_pts"]),
        "garbage_time_flag": garbage,
    }
    return [home_row, away_row]
