"""Stdlib-only characterization tests for src/core."""

import unittest

from src.core.parser import NBAPlayByPlayParser
from src.core.reconstructor import DeterministicStateReconstructor
from src.core.season import game_id_to_season
from src.core.stints import StintAggregator, game_stint_to_team_rows
from src.core.types import canonical_lineup_key


class TestCorePipeline(unittest.TestCase):
    def test_game_id_to_season(self) -> None:
        self.assertEqual(game_id_to_season("0022500001"), "2025-26")
        self.assertEqual(game_id_to_season("0042400101"), "2024-25")

    def test_canonical_lineup_key(self) -> None:
        self.assertEqual(canonical_lineup_key([5, 1, 3, 2, 4]), "1,2,3,4,5")
        self.assertEqual(canonical_lineup_key("[5, 1, 3, 2, 4]"), "1,2,3,4,5")
        self.assertEqual(canonical_lineup_key("5, 1, 3, 2, 4"), "1,2,3,4,5")

    def test_parse_reconstruct_and_aggregate(self) -> None:
        payload = {
            "game": {
                "gameId": "0022500099",
                "actions": [
                    {
                        "actionNumber": 1,
                        "actionType": "period",
                        "subType": "start",
                        "period": 1,
                        "clock": "PT12M00.00S",
                        "description": "Start of 1st Period",
                    },
                    {
                        "actionNumber": 2,
                        "actionType": "Made Shot",
                        "subType": "driving layup",
                        "period": 1,
                        "clock": "PT11M40.00S",
                        "location": "h",
                        "description": "Alice Layup (2 PTS)",
                        "personId": 1,
                        "scoreHome": "2",
                        "scoreAway": "0",
                    },
                    {
                        "actionNumber": 3,
                        "actionType": "substitution",
                        "subType": "out",
                        "period": 1,
                        "clock": "PT11M00.00S",
                        "location": "h",
                        "description": "SUB: Bob FOR Alice",
                        "personId": 1,
                        "playerName": "Alice",
                    },
                    {
                        "actionNumber": 4,
                        "actionType": "rebound",
                        "subType": "defensive",
                        "period": 1,
                        "clock": "PT10M50.00S",
                        "location": "h",
                        "description": "Bob REBOUND (Off:0 Def:1)",
                        "personId": 6,
                        "playerName": "Bob",
                    },
                    {
                        "actionNumber": 5,
                        "actionType": "period",
                        "subType": "end",
                        "period": 1,
                        "clock": "PT00M00.00S",
                        "description": "End of 1st Period",
                    },
                ],
            }
        }
        events = NBAPlayByPlayParser().parse_play_by_play(payload, "0022500099")
        self.assertEqual(len(events), 5)

        reconstructor = DeterministicStateReconstructor(
            home_starters=[1, 2, 3, 4, 5],
            away_starters=[10, 11, 12, 13, 14],
        )
        annotated = reconstructor.process_events(events)
        self.assertEqual(len(annotated), 5)
        self.assertEqual(annotated[0]["home_lineup"], [1, 2, 3, 4, 5])
        self.assertEqual(annotated[3]["home_lineup"], [2, 3, 4, 5, 6])

        stints = StintAggregator().aggregate_stints(annotated)
        self.assertEqual(len(stints), 2)
        self.assertEqual(stints[0]["home_pts"], 2)
        self.assertEqual(stints[0]["duration"], 60.0)

        rows = game_stint_to_team_rows(
            stints[0], home_team_id=100, away_team_id=200, season="2025-26"
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["stint_id"].endswith("_h"))
        self.assertTrue(rows[1]["stint_id"].endswith("_a"))


if __name__ == "__main__":
    unittest.main()
