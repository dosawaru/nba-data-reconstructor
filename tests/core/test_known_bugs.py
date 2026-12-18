"""Executable witnesses for known open bugs found during review.

Each test uses expectedFailure so the suite stays green on the behavior-preserving
branch and fails with an unexpected success once the underlying bug is fixed.
"""

import unittest

from src.core.parser import NBAPlayByPlayParser
from src.core.stints import StintAggregator
from src.core.types import canonical_lineup_key


def _make_annotated_event(eventnum: int, clock: str, **overrides):
    base = {
        "event_id": eventnum,
        "game_id": "0022500099",
        "eventnum": eventnum,
        "period": 1,
        "pctimestring": clock,
        "eventmsgtype": 0,
        "eventmsgactiontype": 0,
        "homedescription": None,
        "neutraldescription": None,
        "visitordescription": None,
        "score": None,
        "scoremargin": None,
        "player1_id": None,
        "player2_id": None,
        "player3_id": None,
        "home_lineup": [1, 2, 3, 4, 5],
        "away_lineup": [10, 11, 12, 13, 14],
    }
    base.update(overrides)
    return base


class TestKnownBugs(unittest.TestCase):
    @unittest.expectedFailure
    def test_canonical_lineup_key_sorts_string_ids_numerically(self) -> None:
        # 6,620/15,849 stored priors fail API lookup because List[str] sorts lexicographically.
        ids = ["101108", "201572", "1627739", "1627884", "1628381"]
        self.assertEqual(canonical_lineup_key(ids), "101108,201572,1627739,1627884,1628381")

    @unittest.expectedFailure
    def test_made_free_throw_by_missi_is_scored_as_made(self) -> None:
        # 57 made FTs across 30 games were scored as misses because '"miss" not in desc' matched 'Missi'.
        events = [
            _make_annotated_event(
                1,
                "11:00",
                eventmsgtype=3,
                homedescription="Missi Free Throw 1 of 2 (1 PTS)",
                player1_id=1,
            ),
        ]
        stints = StintAggregator().aggregate_stints(events)
        self.assertEqual(stints[0]["home_pts"], 1)
        self.assertEqual(stints[0]["home_ftm"], 1)

    @unittest.expectedFailure
    def test_heave_action_type_is_not_dropped_as_zero(self) -> None:
        # 1,093 2025-26 heaves were mapped to eventmsgtype=0 instead of 1 or 2.
        payload = {
            "game": {
                "gameId": "0022500099",
                "actions": [
                    {
                        "actionNumber": 1,
                        "actionType": "heave",
                        "shotResult": "Missed",
                        "period": 1,
                        "clock": "PT00M01.00S",
                        "location": "h",
                        "description": "MISS Player 55' 3PT Heave",
                        "personId": 1,
                    }
                ],
            }
        }
        events = NBAPlayByPlayParser().parse_play_by_play(payload, "0022500099")
        self.assertEqual(events[0]["eventmsgtype"], 2)

    @unittest.expectedFailure
    def test_neutral_foul_with_no_side_is_not_credited_to_away(self) -> None:
        # 176 side=None head-coach technical fouls fell into the 'else' branch for away_pf.
        events = [
            _make_annotated_event(
                1,
                "10:00",
                eventmsgtype=6,
                neutraldescription="Coach Technical Foul",
                player1_id=None,
            ),
        ]
        stints = StintAggregator().aggregate_stints(events)
        self.assertEqual(stints[0]["away_pf"], 0)
        self.assertEqual(stints[0]["home_pf"], 0)

    @unittest.expectedFailure
    def test_stint_possessions_are_not_negative(self) -> None:
        # 438 stints across 351 games had negative possessions when oreb > fga.
        events = [
            _make_annotated_event(
                1,
                "10:00",
                eventmsgtype=4,
                homedescription="Alice REBOUND (Off:1 Def:0)",
                player1_id=1,
            ),
        ]
        stints = StintAggregator().aggregate_stints(events)
        self.assertGreaterEqual(stints[0]["home_possessions"], 0)

    @unittest.expectedFailure
    def test_substitution_lookup_does_not_cross_teams_on_substring(self) -> None:
        # Shared surname/substring roster map caused cross-team overlap in 160/1,230 games.
        payload = {
            "game": {
                "gameId": "0022500099",
                "actions": [
                    {
                        "actionNumber": 1,
                        "actionType": "substitution",
                        "period": 1,
                        "clock": "PT09M00.00S",
                        "location": "h",
                        "description": "SUB: Williams FOR Alice",
                        "personId": 1,
                        "playerName": "Alice",
                    },
                    {
                        "actionNumber": 2,
                        "actionType": "rebound",
                        "period": 1,
                        "clock": "PT08M50.00S",
                        "location": "v",
                        "description": "Williams REBOUND (Off:0 Def:1)",
                        "personId": 10,
                        "playerName": "Williams",
                    },
                ],
            }
        }
        events = NBAPlayByPlayParser().parse_play_by_play(payload, "0022500099")
        self.assertNotEqual(events[0]["player2_id"], 10)


if __name__ == "__main__":
    unittest.main()
