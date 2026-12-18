# nba-data-reconstructor

Deterministic NBA play-by-play lineup reconstruction, stint aggregation, Bayesian shrinkage priors, and a FastAPI prediction endpoint.

## Architecture

The codebase is split into a pure core and thin I/O adapters.

- `src/core/` uses only the Python standard library and `src.core.*`. It owns parsing, season inference, lineup key normalization, deterministic lineup reconstruction, and stint aggregation. It never touches PostgreSQL, HTTP, environment variables, or disk.
- `src/ml/` uses only numpy, pandas, scikit-learn, and `src.core.*`. It owns feature extraction, Random Forest training, Bayesian shrinkage, and season backtest math.
- `src/io/` owns all side effects behind explicit factories and paths (`Settings`, PostgreSQL schema and queries, scoped NBA API HTTP clients and disk caches, and joblib/CSV artifact I/O). Importing any module in `src/io/` performs no network, database, or filesystem work.
- `src/api/` is a thin FastAPI adapter exposing `POST /api/v1/predict-lineup` via `create_app()`.
- `src/cli.py` is the single CLI entrypoint (`python -m src.cli <command>`).

## Setup

Python 3.11 or newer is required. `pyproject.toml` is the single dependency manifest.

```powershell
python -m venv venv
.\venv\Scripts\pip install -e ".[api]"
```

Set `DATABASE_URL` in `.env` (or the environment) before running database commands.

## Pipeline commands

Run `python -m src.cli --help` for full flags.

1. `python -m src.cli init-db`
2. `python -m src.cli ingest-pbp --start 1 --end 1230`
3. `python -m src.cli build-stints --season 2025-26`
4. `python -m src.cli extract-features --season 2025-26`
5. `python -m src.cli train-rf --season 2025-26`
6. `python -m src.cli build-priors --season 2025-26`
7. `python -m src.cli backtest --season 2025-26`
8. `python -m src.cli trace-game --season 2025-26 --game-id 0022500001`
9. `python -m src.cli serve --host 127.0.0.1 --port 8000`

## Verification

Core tests run with only the Python standard library (including the AST purity gate enforcing `src/core/` imports).

```powershell
python -I -m unittest discover -s tests/core -t .
```

Run the full suite (core, ML pins, and API pins) inside the virtual environment.

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests
```
