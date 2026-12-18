"""Single CLI entrypoint wiring src.io, src.core, src.ml, and src.api."""

import argparse
import logging
from pathlib import Path
import time
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s - %(levelname)s - %(message)s")


def _cmd_init_db(args: argparse.Namespace) -> int:
    from src.io.config import Settings
    from src.io.db import init_schema, make_engine

    settings = Settings.from_env()
    engine = make_engine(settings.require_database_url())
    deleted = init_schema(engine)
    logger.info("Initialized schema (removed %d duplicate events)", deleted)
    return 0


def _cmd_ingest_pbp(args: argparse.Namespace) -> int:
    from src.core.parser import NBAPlayByPlayParser
    from src.io.config import Settings
    from src.io.db import make_engine, replace_game_events
    from src.io.nba_client import NBAPlayByPlayClient

    settings = Settings.from_env()
    engine = make_engine(settings.require_database_url())
    client = NBAPlayByPlayClient(settings.pbp_cache_path)
    parser = NBAPlayByPlayParser()

    game_ids: List[str]
    if args.game_id:
        game_ids = [str(args.game_id)]
    elif args.game_ids_file:
        path = Path(args.game_ids_file)
        game_ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        game_ids = [f"{args.prefix}{n:05d}" for n in range(args.start, args.end + 1)]

    loaded = 0
    for gid in game_ids:
        try:
            logger.info("Processing game %s", gid)
            raw_payload = client.fetch_game_events(gid)
            parsed = parser.parse_play_by_play(raw_payload, gid)
            if not parsed:
                logger.error("No events parsed for game %s", gid)
                continue
            count = replace_game_events(engine, gid, parsed)
            logger.info("Loaded %d events for game %s", count, gid)
            loaded += 1
        except Exception as exc:
            logger.warning("Skipping %s: %s", gid, exc)
            if len(game_ids) == 1:
                raise
    logger.info("Ingested %d/%d games", loaded, len(game_ids))
    return 0


def _build_stints_for_game(
    engine,
    boxscore,
    aggregator,
    game_id: str,
) -> int:
    from src.core.reconstructor import DeterministicStateReconstructor
    from src.core.season import game_id_to_season
    from src.core.stints import game_stint_to_team_rows
    from src.io.db import fetch_game_events, replace_game_stints

    raw_events = fetch_game_events(engine, game_id)
    if not raw_events:
        logger.warning("Skipping %s: no events in database", game_id)
        return 0

    home_starters, away_starters = boxscore.get_starting_lineups(game_id)
    game_info = boxscore.get_game_info(game_id)
    home_team_id = int(game_info["home_team_id"])
    away_team_id = int(game_info["away_team_id"])
    season = game_id_to_season(game_id)

    reconstructor = DeterministicStateReconstructor(
        home_starters=home_starters,
        away_starters=away_starters,
    )
    annotated = reconstructor.process_events(raw_events)
    game_stints = aggregator.aggregate_stints(annotated)

    team_rows = []
    for stint in game_stints:
        team_rows.extend(
            game_stint_to_team_rows(
                stint,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                season=season,
            )
        )
    count = replace_game_stints(engine, game_id, team_rows)
    logger.info("Loaded %d stint rows for game %s (%s)", count, game_id, season)
    return count


def _cmd_build_stints(args: argparse.Namespace) -> int:
    from src.core.stints import StintAggregator
    from src.io.config import Settings
    from src.io.db import list_game_ids, make_engine
    from src.io.nba_client import BoxscoreClient

    settings = Settings.from_env()
    engine = make_engine(settings.require_database_url())
    boxscore = BoxscoreClient(settings.boxscore_cache_dir)
    aggregator = StintAggregator()
    missed_path = Path(args.missed_file) if args.missed_file else settings.missed_games_path

    if args.game_id:
        _build_stints_for_game(engine, boxscore, aggregator, str(args.game_id))
        return 0

    if args.retry_missed:
        if not missed_path.exists():
            logger.warning("No missed-games file at %s", missed_path)
            return 0
        game_ids = sorted(
            {line.strip() for line in missed_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        )
    else:
        game_ids = list_game_ids(engine, season=args.season)
        if args.resume_from > 1:
            game_ids = [gid for gid in game_ids if int(gid[-5:]) >= args.resume_from]
        if args.limit is not None:
            game_ids = game_ids[: args.limit]

    if not game_ids:
        logger.warning("No games to process")
        return 0

    total = 0
    missed: List[str] = []
    for gid in game_ids:
        try:
            total += _build_stints_for_game(engine, boxscore, aggregator, gid)
        except Exception as exc:
            logger.warning("Skipping %s: %s", gid, exc)
            missed.append(gid)
        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    if args.retry_missed:
        missed_path.parent.mkdir(parents=True, exist_ok=True)
        missed_path.write_text("".join(f"{gid}\n" for gid in missed), encoding="utf-8")
        logger.info(
            "Missed retry: wrote %d stint rows; %d recovered, %d still missing",
            total,
            len(game_ids) - len(missed),
            len(missed),
        )
    elif missed:
        missed_path.parent.mkdir(parents=True, exist_ok=True)
        with missed_path.open("a", encoding="utf-8") as f:
            for gid in missed:
                f.write(f"{gid}\n")
        logger.warning("Missed %d games (appended to %s)", len(missed), missed_path)

    logger.info("Wrote %d stint rows across %d/%d games", total, len(game_ids) - len(missed), len(game_ids))
    return 0


def _cmd_extract_features(args: argparse.Namespace) -> int:
    from src.io.artifacts import save_features, save_lineup_summary_csv, summary_csv_path
    from src.io.config import Settings
    from src.io.db import fetch_stints_df, make_engine
    from src.io.nba_client import load_player_baselines
    from src.ml.features import FeatureConfig, build_lineup_summary, build_stint_features

    settings = Settings.from_env()
    engine = make_engine(settings.require_database_url())
    cfg = FeatureConfig(
        min_stint_seconds=args.min_seconds,
        min_stint_possessions=args.min_possessions,
    )
    stints_df = fetch_stints_df(engine, args.season, cfg.min_stint_seconds, cfg.min_stint_possessions)
    baselines = load_player_baselines(args.season, settings.player_baselines_cache_dir)
    X, y, enriched = build_stint_features(stints_df, baselines, cfg)

    out_dir = Path(args.output_dir) if args.output_dir else settings.processed_dir
    x_path, y_path = save_features(X, y, out_dir, args.season)
    logger.info("Saved features to %s and %s (shape=%s)", x_path, y_path, X.shape)

    if not args.skip_summary_csv:
        csv_path = Path(args.summary_csv) if args.summary_csv else summary_csv_path(out_dir, args.season)
        summary_df = build_lineup_summary(enriched)
        save_lineup_summary_csv(summary_df, csv_path)
        logger.info("Saved %d lineup summary rows to %s", len(summary_df), csv_path)
    return 0


def _cmd_train_rf(args: argparse.Namespace) -> int:
    from src.io.artifacts import load_features, save_rf_model
    from src.io.config import Settings
    from src.ml.rf import BaselineRandomForest

    settings = Settings.from_env(load_dotenv_file=False)
    feature_dir = Path(args.feature_dir) if args.feature_dir else settings.processed_dir
    model_path = Path(args.model_path) if args.model_path else settings.rf_model_path

    X, y = load_features(feature_dir, args.season)
    regressor = BaselineRandomForest(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
    )
    rmse = regressor.train_and_evaluate(X, y, test_size=args.test_size)
    save_rf_model(regressor.model, model_path)
    logger.info("Saved RF model to %s (RMSE=%.3f)", model_path, rmse)
    return 0


def _cmd_build_priors(args: argparse.Namespace) -> int:
    import numpy as np

    from src.io.artifacts import load_lineup_summary_csv, load_rf_model, save_priors, summary_csv_path
    from src.io.config import Settings
    from src.ml.features import FEATURE_COLUMNS
    from src.ml.shrinkage import BayesianHyperparameters, regularize_lineups, to_prior_records

    settings = Settings.from_env(load_dotenv_file=False)
    csv_path = Path(args.summary_csv) if args.summary_csv else summary_csv_path(settings.processed_dir, args.season)
    model_path = Path(args.model_path) if args.model_path else settings.rf_model_path
    out_path = Path(args.output_path) if args.output_path else settings.priors_path

    df_lineups = load_lineup_summary_csv(csv_path)
    missing_cols = set(FEATURE_COLUMNS) - set(df_lineups.columns)
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")

    feature_matrix = df_lineups[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    rf_model = load_rf_model(model_path)
    params = BayesianHyperparameters(min_exposure_threshold=args.min_exposure)
    regularized = regularize_lineups(rf_model, df_lineups, feature_matrix, params)
    records = to_prior_records(regularized)
    save_priors(records, out_path)
    logger.info("Saved %d production priors to %s", len(records), out_path)
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    from src.io.artifacts import load_priors
    from src.io.config import Settings
    from src.io.db import fetch_home_stints_df, make_engine
    from src.ml.evaluate import EvaluationConfig, build_priors_map, evaluate_season

    settings = Settings.from_env()
    priors_path = Path(args.priors_path) if args.priors_path else settings.priors_path
    priors_map, default_prior = build_priors_map(load_priors(priors_path))
    engine = make_engine(settings.require_database_url())
    stints_df = fetch_home_stints_df(engine, args.season)
    report = evaluate_season(
        stints_df,
        priors_map,
        default_prior,
        EvaluationConfig(home_court_advantage=args.hca),
    )

    print(f"\nBACKTEST REPORT ({args.season})")
    print(f"Total games evaluated: {report.total_games_evaluated}")
    print(f"Mean absolute error:   {report.mean_absolute_error:.2f} pts")
    print(f"Root mean square err:  {report.root_mean_square_error:.2f} pts")
    print(f"Within 3 points:       {report.within_3_points_pct:.2f}%")
    print(f"Within 5 points:       {report.within_5_points_pct:.2f}%")
    print(f"Prior hit rate:        {report.prior_hit_rate_pct:.2f}%\n")
    return 0


def _format_short_lineup(resolver, ids) -> str:
    from src.ml.evaluate import as_id_list

    names = resolver.resolve_lineup(as_id_list(ids))
    return ", ".join(n.rsplit(" (", 1)[0] for n in names)


def _cmd_trace_game(args: argparse.Namespace) -> int:
    from src.core.types import canonical_lineup_key
    from src.io.artifacts import load_priors
    from src.io.config import Settings
    from src.io.db import fetch_home_stints_df, make_engine
    from src.io.nba_client import BoxscoreClient, PlayerNameResolver
    from src.ml.evaluate import build_priors_map

    settings = Settings.from_env()
    priors_path = Path(args.priors_path) if args.priors_path else settings.priors_path
    priors_map, _ = build_priors_map(load_priors(priors_path))
    engine = make_engine(settings.require_database_url())
    df = fetch_home_stints_df(engine, args.season, game_id=args.game_id)
    if df.empty:
        print(f"No stints found for season {args.season} (Game ID: {args.game_id})")
        return 1

    target_game_id = str(args.game_id or df["game_id"].iloc[0])
    df = df[df["game_id"].astype(str) == target_game_id]
    resolver = PlayerNameResolver()
    box = BoxscoreClient(settings.boxscore_cache_dir)
    try:
        info = box.get_game_info(target_game_id)
        header = f"{info['away_team']} @ {info['home_team']} | {info['game_date']} | game_id={target_game_id}"
    except Exception as exc:
        logger.warning("Could not fetch game info for %s: %s", target_game_id, exc)
        header = f"game_id={target_game_id}"

    print(f"\nDIAGNOSTIC TRACE: {header}")
    game_proj = 0.0
    game_actual = 0.0
    total_poss = 0.0
    for _, row in df.iterrows():
        h_prior = priors_map.get(canonical_lineup_key(row["home_lineup"]), 0.0)
        a_prior = priors_map.get(canonical_lineup_key(row["away_lineup"]), 0.0)
        poss = float(row["possessions"])
        expected = (h_prior - a_prior) * (poss / 100.0)
        actual = float(row["points_scored"] - row["points_allowed"])
        print(
            f"\nStint {row['stint_id']} | poss={poss:.1f} | "
            f"home_prior={h_prior:+.1f} away_prior={a_prior:+.1f} | "
            f"proj={expected:+.2f} actual={actual:+.1f}"
        )
        print(f"  HOME: {_format_short_lineup(resolver, row['home_lineup'])}")
        print(f"  AWAY: {_format_short_lineup(resolver, row['away_lineup'])}")
        game_proj += expected
        game_actual += actual
        total_poss += poss

    hca_pts = args.hca * (total_poss / 100.0)
    final_proj = game_proj + hca_pts
    print(f"\nRaw projected margin:   {game_proj:+.2f}")
    print(f"Home court advantage:   {hca_pts:+.2f}")
    print(f"Final projected margin: {final_proj:+.2f}")
    print(f"Actual final margin:    {game_actual:+.2f}")
    print(f"Absolute error:         {abs(final_proj - game_actual):.2f}\n")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.reload:
        uvicorn.run("src.api.main:app", host=args.host, port=args.port, reload=True)
    else:
        from src.api.main import create_app

        priors_path = Path(args.priors_path) if args.priors_path else None
        uvicorn.run(create_app(priors_path=priors_path), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="NBA play-by-play reconstruction, stint modeling, and inference CLI.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="Create tables and deduplicate play-by-play events")
    p_init.set_defaults(func=_cmd_init_db)

    p_ingest = sub.add_parser("ingest-pbp", help="Fetch, parse, and load play-by-play events")
    p_ingest.add_argument("--game-id", help="Single 10-digit NBA game ID")
    p_ingest.add_argument("--game-ids-file", help="Text file with one game ID per line")
    p_ingest.add_argument("--prefix", default="00225", help="5-digit season prefix (default: 00225)")
    p_ingest.add_argument("--start", type=int, default=1, help="Start game number (default: 1)")
    p_ingest.add_argument("--end", type=int, default=1230, help="End game number (default: 1230)")
    p_ingest.set_defaults(func=_cmd_ingest_pbp)

    p_stints = sub.add_parser("build-stints", help="Reconstruct lineups and aggregate team stints")
    p_stints.add_argument("--game-id", help="Single game ID to rebuild")
    p_stints.add_argument("--season", default="2025-26", help="Season label (default: 2025-26)")
    p_stints.add_argument("--resume-from", type=int, default=1, help="Minimum 5-digit game suffix")
    p_stints.add_argument("--limit", type=int, default=None, help="Max games to process")
    p_stints.add_argument("--retry-missed", action="store_true", help="Retry missed-games file")
    p_stints.add_argument("--missed-file", default=None, help="Override missed-games text file path")
    p_stints.add_argument("--sleep-seconds", type=float, default=4.0, help="Delay between games")
    p_stints.set_defaults(func=_cmd_build_stints)

    p_feat = sub.add_parser("extract-features", help="Build stint feature matrix and lineup summary CSV")
    p_feat.add_argument("--season", default="2025-26", help="Season label (default: 2025-26)")
    p_feat.add_argument("--output-dir", default=None, help="Override processed output directory")
    p_feat.add_argument("--summary-csv", default=None, help="Override lineup summary CSV path")
    p_feat.add_argument("--skip-summary-csv", action="store_true", help="Skip writing lineup CSV")
    p_feat.add_argument("--min-seconds", type=float, default=15.0, help="Min stint duration (s)")
    p_feat.add_argument("--min-possessions", type=float, default=2.0, help="Min stint possessions")
    p_feat.set_defaults(func=_cmd_extract_features)

    p_rf = sub.add_parser("train-rf", help="Train and save the baseline Random Forest regressor")
    p_rf.add_argument("--season", default="2025-26", help="Season label (default: 2025-26)")
    p_rf.add_argument("--feature-dir", default=None, help="Override feature input directory")
    p_rf.add_argument("--model-path", default=None, help="Override output model path")
    p_rf.add_argument("--n-estimators", type=int, default=150)
    p_rf.add_argument("--max-depth", type=int, default=10)
    p_rf.add_argument("--random-state", type=int, default=42)
    p_rf.add_argument("--test-size", type=float, default=0.2)
    p_rf.set_defaults(func=_cmd_train_rf)

    p_priors = sub.add_parser("build-priors", help="Compute and save Bayesian shrinkage priors")
    p_priors.add_argument("--season", default="2025-26", help="Season label (default: 2025-26)")
    p_priors.add_argument("--summary-csv", default=None, help="Override lineup summary CSV path")
    p_priors.add_argument("--model-path", default=None, help="Override RF model path")
    p_priors.add_argument("--output-path", default=None, help="Override output priors path")
    p_priors.add_argument("--min-exposure", type=float, default=10.0)
    p_priors.set_defaults(func=_cmd_build_priors)

    p_bt = sub.add_parser("backtest", help="Evaluate season-level projected vs actual margins")
    p_bt.add_argument("--season", default="2025-26", help="Season label (default: 2025-26)")
    p_bt.add_argument("--priors-path", default=None, help="Override priors file path")
    p_bt.add_argument("--hca", type=float, default=2.45, help="Home court advantage per 100 poss")
    p_bt.set_defaults(func=_cmd_backtest)

    p_trace = sub.add_parser("trace-game", help="Print per-stint diagnostic trace for one game")
    p_trace.add_argument("--season", default="2025-26", help="Season label (default: 2025-26)")
    p_trace.add_argument("--game-id", default=None, help="Game ID (defaults to first in season)")
    p_trace.add_argument("--priors-path", default=None, help="Override priors file path")
    p_trace.add_argument("--hca", type=float, default=2.45, help="Home court advantage per 100 poss")
    p_trace.set_defaults(func=_cmd_trace_game)

    p_serve = sub.add_parser("serve", help="Run the FastAPI lineup prediction server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--priors-path", default=None, help="Override priors file path")
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
