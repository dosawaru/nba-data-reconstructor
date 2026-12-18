# nba-data-reconstructor

This repository reconstructs five-player NBA lineups from PlayByPlayV3 logs, aggregates them into team-level stints, fits a baseline Random Forest and empirical Bayes shrinkage priors, and serves prior lookups over FastAPI.

## Requirements and setup

Install Python 3.11 or newer. The file `pyproject.toml` is the single dependency manifest.

1. Create a virtual environment in `venv`.

	```powershell
	python -m venv venv
	```

2. Install the package and the optional API dependencies.

	```powershell
	.\venv\Scripts\pip install -e ".[api]"
	```

3. For database commands, set `DATABASE_URL` in `.env` or in your shell environment. Commands that only run offline tests or serve local priors do not need PostgreSQL.

## How the pipeline fits together

The codebase separates pure logic from side effects across four packages under `src/` and one CLI in `src/cli.py`.

| Stage | Command | Modules | Reads | Writes |
| --- | --- | --- | --- | --- |
| Initialize schema | `python -m src.cli init-db` | `src.io.db` | `DATABASE_URL` | Tables `play_by_play_events` and `pbp_stints` |
| Ingest play-by-play | `python -m src.cli ingest-pbp` | `src.io.nba_client`, `src.core.parser`, `src.io.db` | `stats.nba.com`, `nba_pbp_cache.sqlite` | Rows in `play_by_play_events` |
| Build stints | `python -m src.cli build-stints` | `src.io.db`, `src.io.nba_client`, `src.core.reconstructor`, `src.core.stints` | `play_by_play_events`, `data/cache/boxscore/` | Two rows per stint (`_h`, `_a`) in `pbp_stints` |
| Extract features | `python -m src.cli extract-features` | `src.io.db`, `src.io.nba_client`, `src.ml.features`, `src.io.artifacts` | `pbp_stints`, `data/cache/player_baselines/` | `data/processed/x_<season>.joblib`, `y_<season>.joblib`, `season_<years>_reconstructed_states.csv` |
| Train Random Forest | `python -m src.cli train-rf` | `src.io.artifacts`, `src.ml.rf` | `data/processed/x_<season>.joblib`, `y_<season>.joblib` | `models/weights/baseline_rf_model.joblib` |
| Build priors | `python -m src.cli build-priors` | `src.io.artifacts`, `src.ml.shrinkage` | Summary CSV, RF model | `models/weights/bayesian_shrinkage_priors.joblib` |
| Evaluate season | `python -m src.cli backtest` | `src.io.artifacts`, `src.io.db`, `src.ml.evaluate` | Priors file, home rows in `pbp_stints` | Printed MAE, RMSE, hit rate |
| Trace one game | `python -m src.cli trace-game` | `src.io.artifacts`, `src.io.db`, `src.io.nba_client`, `src.ml.evaluate` | Priors file, `pbp_stints`, boxscore cache | Printed stint ledger |
| Serve API | `python -m src.cli serve` | `src.api.main`, `src.io.artifacts`, `src.core.types` | `models/weights/bayesian_shrinkage_priors.joblib` | HTTP endpoint `POST /api/v1/predict-lineup` |

## Run the pipeline

Run `python -m src.cli --help` or `python -m src.cli <command> --help` to inspect all flags. The full sequence for the 2025-26 season runs in this order.

1. `.\venv\Scripts\python.exe -m src.cli init-db`
2. `.\venv\Scripts\python.exe -m src.cli ingest-pbp --prefix 00225 --start 1 --end 1230`
3. `.\venv\Scripts\python.exe -m src.cli build-stints --season 2025-26`
4. `.\venv\Scripts\python.exe -m src.cli extract-features --season 2025-26`
5. `.\venv\Scripts\python.exe -m src.cli train-rf --season 2025-26`
6. `.\venv\Scripts\python.exe -m src.cli build-priors --season 2025-26`
7. `.\venv\Scripts\python.exe -m src.cli backtest --season 2025-26`
8. `.\venv\Scripts\python.exe -m src.cli trace-game --season 2025-26 --game-id 0022500001`
9. `.\venv\Scripts\python.exe -m src.cli serve --host 127.0.0.1 --port 8000`

To retry games recorded as failures during `build-stints`, run `.\venv\Scripts\python.exe -m src.cli build-stints --retry-missed`.

## Query the API

Start the server with `serve`, then send five player IDs to `POST /api/v1/predict-lineup`.

```json
{
	"player_ids": ["101108", "1641738", "1642353", "1642920", "1642949"]
}
```

The endpoint returns `200` with `lineup_id`, `total_possessions`, `shrinkage_factor_b`, `posterior_net_rating`, and `posterior_std_error`. It returns `404` when the lineup key is not present in the loaded priors file.

## Verify a change

Run the standard-library core suite from a clean checkout without `venv`, `.env`, PostgreSQL, or network access. This suite includes architecture boundary checks, the `pyproject.toml` dependency check, core pipeline tests, and expected-failure witnesses for known bugs.

```powershell
python -I -m unittest discover -s tests/core -t .
```

Run the full suite inside `venv` to add ML pins, API pins, and the side-effect-free import test for `src/io/` and `src/api/`.

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -t .
```

## Known open bugs

Known behavior defects from an audit of the 2025-26 season are tracked as `@unittest.expectedFailure` witnesses in `tests/core/test_known_bugs.py`.
