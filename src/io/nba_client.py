"""NBA API HTTP clients and disk caches (no global requests monkey-patching)."""

import json
import logging
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from nba_api.stats.endpoints import boxscoresummaryv3, boxscoretraditionalv3, leaguedashplayerstats
from nba_api.stats.static import players, teams
import requests
from requests.exceptions import ChunkedEncodingError, ConnectionError, ReadTimeout
import requests_cache

logger = logging.getLogger(__name__)

BOXSCORE_RETRYABLE = (
    ReadTimeout,
    ConnectionError,
    ChunkedEncodingError,
    ValueError,
    OSError,
    TypeError,
    KeyError,
    AttributeError,
)
BASELINE_RETRYABLE = (ReadTimeout, ConnectionError, ChunkedEncodingError, ValueError, OSError)


class NBAPlayByPlayClient:
    """Fetch PlayByPlayV3 JSON from stats.nba.com using a scoped SQLite cache."""

    def __init__(self, cache_path: Path) -> None:
        self.base_url = "https://stats.nba.com/stats/playbyplayv3"
        self.cache_path = cache_path
        self.headers = {
            "Host": "stats.nba.com",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "x-nba-stats-origin": "stats",
            "x-nba-stats-token": "true",
            "Connection": "keep-alive",
            "Referer": "https://www.nba.com/",
            "Origin": "https://www.nba.com",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-site",
        }
        self._session: Optional[requests_cache.CachedSession] = None

    def _get_session(self) -> requests_cache.CachedSession:
        if self._session is None:
            self._session = requests_cache.CachedSession(
                str(self.cache_path), backend="sqlite", expire_after=-1
            )
        return self._session

    def fetch_game_events(self, game_id: str, max_retries: int = 5) -> dict:
        params = {"EndPeriod": "10", "GameID": game_id, "StartPeriod": "1"}
        retries = 0
        backoff_factor = 2
        session = self._get_session()

        while retries < max_retries:
            try:
                response = session.get(
                    url=self.base_url,
                    headers=self.headers,
                    params=params,
                    timeout=(6, 30),
                )
                if getattr(response, "from_cache", False):
                    logger.info("Game %s: loaded from local SQLite cache.", game_id)
                    return response.json()
                if response.status_code == 200:
                    logger.info("Game %s: fetched from live API.", game_id)
                    return response.json()
                if response.status_code == 429:
                    wait_time = (backoff_factor ** retries) + random.uniform(0.5, 1.5)
                    logger.warning("Rate limited (429) on %s. Backing off %.2fs...", game_id, wait_time)
                    time.sleep(wait_time)
                    retries += 1
                else:
                    logger.error("Unexpected status %s on game %s.", response.status_code, game_id)
                    response.raise_for_status()
            except (ReadTimeout, requests.exceptions.ConnectTimeout) as e:
                wait_time = (backoff_factor ** retries) + random.uniform(1.0, 2.0)
                logger.warning("Timeout on %s (%s). Retrying in %.2fs...", game_id, type(e).__name__, wait_time)
                time.sleep(wait_time)
                retries += 1
            except requests.exceptions.RequestException as e:
                logger.error("Network exception on %s: %s", game_id, e)
                time.sleep(backoff_factor ** retries)
                retries += 1

        raise RuntimeError(f"Fatal Error: Max retries exceeded for Game ID {game_id}")


class BoxscoreClient:
    """Fetch starting lineups and game metadata with a local JSON disk cache."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, kind: str, game_id: str) -> Path:
        return self.cache_dir / f"{kind}_{game_id}.json"

    def _load_cache(self, kind: str, game_id: str) -> Any | None:
        path = self._cache_path(kind, game_id)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info("Cache hit (%s) for game %s", kind, game_id)
            return data
        except Exception as e:
            logger.warning("Bad cache for %s/%s: %s", kind, game_id, e)
            return None

    def _save_cache(self, kind: str, game_id: str, data: Any) -> None:
        with self._cache_path(kind, game_id).open("w", encoding="utf-8") as f:
            json.dump(data, f)

    def get_starting_lineups(self, game_id: str, max_retries: int = 3) -> Tuple[List[int], List[int]]:
        cached = self._load_cache("lineups", game_id)
        if cached is not None:
            return list(cached["home"]), list(cached["away"])

        retries = 0
        while retries < max_retries:
            logger.info("Fetching starting lineup for game %s", game_id)
            try:
                box = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id, timeout=60)
                data = box.get_dict()
                boxscore_data = data.get("boxScoreTraditional", {})
                home_team = boxscore_data.get("homeTeam", {})
                away_team = boxscore_data.get("awayTeam", {})

                home_starters = [
                    int(player.get("personId"))
                    for player in home_team.get("players", [])
                    if player.get("position") and player.get("position").strip() != ""
                ]
                away_starters = [
                    int(player.get("personId"))
                    for player in away_team.get("players", [])
                    if player.get("position") and player.get("position").strip() != ""
                ]
                self._save_cache("lineups", game_id, {"home": home_starters, "away": away_starters})
                return home_starters, away_starters
            except BOXSCORE_RETRYABLE as e:
                wait_time = (3 ** retries) + random.uniform(2.0, 5.0)
                logger.error("Error fetching starting lineup for %s: %s", game_id, e)
                time.sleep(wait_time)
                retries += 1
        raise RuntimeError(f"Failed to fetch starting lineup for game {game_id} after {max_retries} retries")

    def _game_info_from_traditional(self, game_id: str) -> Dict[str, Any]:
        box = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id, timeout=60)
        data = box.get_dict() or {}
        bst = data.get("boxScoreTraditional") or {}
        home_id = int((bst.get("homeTeam") or {})["teamId"])
        away_id = int((bst.get("awayTeam") or {})["teamId"])
        home = teams.find_team_name_by_id(home_id) or {}
        away = teams.find_team_name_by_id(away_id) or {}
        return {
            "game_date": "",
            "home_team": home.get("full_name", str(home_id)),
            "away_team": away.get("full_name", str(away_id)),
            "home_team_id": home_id,
            "away_team_id": away_id,
        }

    def get_game_info(self, game_id: str, max_retries: int = 3) -> Dict[str, Any]:
        cached = self._load_cache("info", game_id)
        if cached is not None:
            return cached

        retries = 0
        while retries < max_retries:
            logger.info("Fetching game info for game %s", game_id)
            try:
                summary = boxscoresummaryv3.BoxScoreSummaryV3(game_id=game_id, timeout=60)
                game = (summary.get_dict() or {}).get("boxScoreSummary") or {}
                if not game.get("homeTeamId"):
                    raise ValueError("boxScoreSummary missing team ids")
                home_id = int(game["homeTeamId"])
                away_id = int(game["awayTeamId"])
                raw_date = str(game.get("gameEt") or game.get("gameTimeUTC") or "")
                game_date = raw_date.split("T")[0] if "T" in raw_date else raw_date[:10]
                home = teams.find_team_name_by_id(home_id) or {}
                away = teams.find_team_name_by_id(away_id) or {}
                info = {
                    "game_date": game_date,
                    "home_team": home.get("full_name", str(home_id)),
                    "away_team": away.get("full_name", str(away_id)),
                    "home_team_id": home_id,
                    "away_team_id": away_id,
                }
                self._save_cache("info", game_id, info)
                return info
            except BOXSCORE_RETRYABLE as e:
                logger.error("Error fetching game info for %s: %s", game_id, e)
                try:
                    info = self._game_info_from_traditional(game_id)
                    self._save_cache("info", game_id, info)
                    return info
                except Exception as fallback_err:
                    wait_time = (3 ** retries) + random.uniform(2.0, 5.0)
                    logger.error("Traditional fallback failed for %s: %s", game_id, fallback_err)
                    time.sleep(wait_time)
                    retries += 1
        raise RuntimeError(f"Failed to fetch game info for game {game_id} after {max_retries} retries")


def _load_baselines_cache(season: str, cache_dir: Path) -> Dict[int, Dict[str, float]] | None:
    path = cache_dir / f"{season.replace('/', '-')}.json"
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        baselines: Dict[int, Dict[str, float]] = {}
        for pid, v in raw.items():
            if "ortg" not in v or "net" not in v:
                return None
            baselines[int(pid)] = {
                "drtg": float(v["drtg"]),
                "usage": float(v["usage"]),
                "ortg": float(v["ortg"]),
                "net": float(v["net"]),
            }
        return baselines
    except Exception as e:
        logger.warning("Bad player-baselines cache for %s: %s", season, e)
        return None


def load_player_baselines(
    season: str,
    cache_dir: Path,
    max_retries: int = 3,
) -> Dict[int, Dict[str, float]]:
    """Load season player OFF/DEF/NET rating and USG_PCT with disk cache and {} fallback."""
    cached = _load_baselines_cache(season, cache_dir)
    if cached is not None:
        return cached

    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            stats = leaguedashplayerstats.LeagueDashPlayerStats(
                season=season,
                season_type_all_star="Regular Season",
                measure_type_detailed_defense="Advanced",
                per_mode_detailed="PerGame",
                timeout=60,
            )
            df = stats.get_data_frames()[0]
            baselines: Dict[int, Dict[str, float]] = {}
            for _, row in df.iterrows():
                drtg, ortg, usg, net = (
                    row.get("DEF_RATING"),
                    row.get("OFF_RATING"),
                    row.get("USG_PCT"),
                    row.get("NET_RATING"),
                )
                if drtg is None or usg is None or ortg is None:
                    continue
                try:
                    drtg_f, ortg_f, usg_f = float(drtg), float(ortg), float(usg)
                    net_f = (ortg_f - drtg_f) if net is None else float(net)
                except (TypeError, ValueError):
                    continue
                if usg_f <= 1.0:
                    usg_f *= 100.0
                baselines[int(row["PLAYER_ID"])] = {
                    "drtg": drtg_f,
                    "ortg": ortg_f,
                    "usage": usg_f,
                    "net": net_f,
                }
            if baselines:
                cache_dir.mkdir(parents=True, exist_ok=True)
                path = cache_dir / f"{season.replace('/', '-')}.json"
                path.write_text(json.dumps({str(k): v for k, v in baselines.items()}), encoding="utf-8")
            return baselines
        except BASELINE_RETRYABLE as e:
            last_error = e
            time.sleep((3 ** attempt) + random.uniform(2.0, 5.0))
        except Exception as e:
            last_error = e
            break

    logger.warning("Failed to load player baselines for %s (%s); using empty map", season, last_error)
    return {}


class PlayerNameResolver:
    """Resolve integer NBA player IDs to 'Full Name (id)' using nba_api static data."""

    def __init__(self) -> None:
        self._id_to_name: Dict[int, str] = {p["id"]: p["full_name"] for p in players.get_players()}

    def resolve_lineup(self, player_ids: List[int]) -> List[str]:
        return [f"{self._id_to_name.get(pid, 'Unknown')} ({pid})" for pid in player_ids]
