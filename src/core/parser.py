import logging
import re
import unicodedata
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

EVENTMSGTYPE_BY_ACTION = {
    "made shot": 1,
    "missed shot": 2,
    "free throw": 3,
    "freethrow": 3,
    "rebound": 4,
    "turnover": 5,
    "foul": 6,
    "violation": 7,
    "substitution": 8,
    "timeout": 9,
    "jump ball": 10,
    "jumpball": 10,
    "ejection": 11,
    "instant replay": 18,
    "stoppage": 20,
}

CLOCK_PATTERN = re.compile(r"PT(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?")
SUB_INCOMING_PATTERN = re.compile(r"SUB:\s+(.+?)\s+FOR")


class NBAPlayByPlayParser:
    """Transform PlayByPlayV3 actions into structured event dicts for storage."""

    def parse_play_by_play(self, raw_payload: Dict[str, Any], game_id: str) -> List[Dict[str, Any]]:
        try:
            actions = (raw_payload.get("game") or {}).get("actions", [])
            if not actions:
                logger.warning(f"No play-by-play events parsed for game {game_id}")
                return []

            roster_map = self._compile_roster_matrix(actions)
            parsed_events = [self._structured_event(a, game_id, roster_map) for a in actions]
            parsed_events = self._merge_shared_eventnums(parsed_events)

            logger.info(f"Parsed {len(parsed_events)} events for game {game_id}")
            return parsed_events
        except Exception as e:
            logger.error(f"Error parsing play-by-play data for game {game_id}: {e}")
            raise

    def normalize_name(self, name: str) -> str:
        if not name:
            return ""
        nfkd_form = unicodedata.normalize("NFKD", name)
        normalized = "".join(c for c in nfkd_form if not unicodedata.combining(c))
        return normalized.strip().lower()

    def _compile_roster_matrix(self, actions: List[Dict[str, Any]]) -> Dict[str, int]:
        roster_map: Dict[str, int] = {}
        for action in actions:
            pid = action.get("personId")
            name = action.get("playerName")
            if pid and name and int(pid) > 0:
                roster_map[self.normalize_name(name)] = int(pid)
        return roster_map

    def _structured_event(
        self, action: Dict[str, Any], game_id: str, roster_map: Dict[str, int]
    ) -> Dict[str, Any]:
        location = (action.get("location") or "").lower()
        description = action.get("description") or None
        score_home = action.get("scoreHome")
        score_away = action.get("scoreAway")

        eventmsgtype = self._eventmsgtype(action)

        player1_id = self._nullable_player_id(action.get("personId"))
        player2_id = None
        player3_id = None

        if eventmsgtype == 8:
            player2_id = self._resolve_incoming_node(description, roster_map)
        else:
            player2_id = self._nullable_player_id(
                action.get("assistPersonId") or action.get("stealPersonId")
            )
            player3_id = self._nullable_player_id(
                action.get("blockPersonId") or action.get("foulDrawnPersonId")
            )

        return {
            "game_id": str(action.get("gameId") or game_id),
            "eventnum": int(action.get("actionNumber") or 0),
            "eventmsgtype": eventmsgtype,
            "eventmsgactiontype": 0,
            "period": int(action.get("period") or 0),
            "pctimestring": self._clock_to_pctime(action.get("clock")),
            "homedescription": description if location == "h" else None,
            "neutraldescription": description if location not in ("h", "v") else None,
            "visitordescription": description if location == "v" else None,
            "score": self._format_score(score_home, score_away),
            "scoremargin": self._format_margin(score_home, score_away),
            "player1_id": player1_id,
            "player2_id": player2_id,
            "player3_id": player3_id,
        }

    def _merge_shared_eventnums(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        merged: Dict[int, Dict[str, Any]] = {}
        order: List[int] = []

        for event in events:
            key = event["eventnum"]
            existing = merged.get(key)
            if existing is None:
                merged[key] = event
                order.append(key)
                continue

            for field in (
                "homedescription",
                "visitordescription",
                "neutraldescription",
                "score",
                "scoremargin",
            ):
                if not existing.get(field) and event.get(field):
                    existing[field] = event[field]

            if not existing.get("eventmsgtype") and event.get("eventmsgtype"):
                existing["eventmsgtype"] = event["eventmsgtype"]

            if not existing.get("player2_id") and event.get("player1_id"):
                existing["player2_id"] = event["player1_id"]
            elif not existing.get("player3_id") and event.get("player1_id"):
                existing["player3_id"] = event["player1_id"]

        return [merged[key] for key in order]

    def _resolve_incoming_node(self, description: str, roster_map: Dict[str, int]) -> Optional[int]:
        match = SUB_INCOMING_PATTERN.search(description)
        if match:
            raw_name = match.group(1)
            normalized_name = self.normalize_name(raw_name)

            if normalized_name in roster_map:
                return roster_map[normalized_name]

            for dict_name, pid in roster_map.items():
                if normalized_name in dict_name or dict_name in normalized_name:
                    return pid

            logger.warning(
                f"Node Resolution Failure: Could not map incoming target '{raw_name}' to integer ID."
            )
        return None

    def _eventmsgtype(self, action: Dict[str, Any]) -> int:
        action_type = (action.get("actionType") or "").strip().lower()
        sub_type = (action.get("subType") or "").strip().lower()
        shot_result = (action.get("shotResult") or "").strip().lower()

        if action_type in {"2pt", "3pt"}:
            return 1 if shot_result == "made" else 2
        if action_type == "period":
            return 13 if "end" in sub_type else 12
        return EVENTMSGTYPE_BY_ACTION.get(action_type, 0)

    def _clock_to_pctime(self, clock: Optional[str]) -> str:
        if not clock:
            return ""
        if ":" in clock and not str(clock).startswith("PT"):
            return str(clock)
        match = CLOCK_PATTERN.fullmatch(str(clock))
        if not match:
            return str(clock)
        minutes = int(match.group(1) or 0)
        seconds = float(match.group(2) or 0)
        return f"{minutes}:{int(seconds):02d}"

    def _format_score(self, score_home: Any, score_away: Any) -> Optional[str]:
        if score_home in (None, "") or score_away in (None, ""):
            return None
        return f"{score_home} - {score_away}"

    def _format_margin(self, score_home: Any, score_away: Any) -> Optional[str]:
        try:
            margin = int(score_home) - int(score_away)
        except (TypeError, ValueError):
            return None
        return "TIE" if margin == 0 else str(margin)

    def _nullable_player_id(self, person_id: Any) -> Optional[int]:
        try:
            player_id = int(person_id)
        except (TypeError, ValueError):
            return None
        return player_id or None
