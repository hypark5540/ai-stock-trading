from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from krx_ai_trader.backtest import (
    BacktestEngine,
    KoreaCostModel,
    performance_metrics,
)
from krx_ai_trader.config import (
    PortfolioConfig,
    ResearchConfig,
    Universe,
    load_research_config,
    load_universe,
)
from krx_ai_trader.data import YahooChartProvider, validate_bars
from krx_ai_trader.features import add_weekly_rebalance_labels, build_feature_panel
from krx_ai_trader.ml import (
    WalkForwardTrainer,
    build_rule_ensemble,
    ml_meta_weights,
    rule_candidate_panel,
)
from krx_ai_trader.reporting import (
    plot_equity_curves,
    plot_risk_return,
    write_research_report,
    write_summary_json,
)
from krx_ai_trader.strategies import build_default_strategies


def _benchmark_engine(
    config: ResearchConfig,
    universe: Universe,
    cost_model: KoreaCostModel,
) -> BacktestEngine:
    benchmark_portfolio = PortfolioConfig(
        max_gross_exposure=1.0,
        max_position_weight=1.0,
        max_positions=1,
        max_adv_participation=1.0,
    )
    return BacktestEngine(
        benchmark_portfolio,
        cost_model,
        initial_capital_krw=config.initial_capital_krw,
        market_by_ticker=universe.market_by_ticker,
    )


def _window_start_after_signal(
    dates: pd.DatetimeIndex,
    first_signal_date: pd.Timestamp,
) -> pd.Timestamp:
    position = int(dates.searchsorted(pd.Timestamp(first_signal_date), side="right"))
    if position >= len(dates):
        raise ValueError("No execution date exists after the first signal date")
    return dates[position]


def _run_window(
    *,
    name: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    bars: pd.DataFrame,
    universe: Universe,
    config: ResearchConfig,
    cost_model: KoreaCostModel,
    signals: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    engine = BacktestEngine(
        config.portfolio,
        cost_model,
        initial_capital_krw=config.initial_capital_krw,
        market_by_ticker=universe.market_by_ticker,
    )
    metrics: list[dict[str, object]] = []
    equity: dict[str, pd.Series] = {}
    trades: list[pd.DataFrame] = []
    for strategy_name, weights in signals.items():
        result = engine.run(
            strategy_name,
            bars,
            weights,
            universe.trading_tickers,
            start_date=start_date,
            end_date=end_date,
        )
        metrics.append(performance_metrics(result))
        equity[strategy_name] = result.daily["equity"]
        if not result.trades.empty:
            tagged = result.trades.copy()
            tagged["evaluation_window"] = name
            trades.append(tagged)

    benchmark_ticker = universe.benchmark.ticker
    benchmark_dates = bars.index.get_level_values("date").unique().sort_values()
    benchmark_signal = pd.DataFrame(
        1.0,
        index=benchmark_dates,
        columns=[benchmark_ticker],
    )
    benchmark = _benchmark_engine(config, universe, cost_model).run(
        "benchmark_kodex200",
        bars,
        benchmark_signal,
        [benchmark_ticker],
        start_date=start_date,
        end_date=end_date,
    )
    metrics.append(performance_metrics(benchmark))
    equity["benchmark_kodex200"] = benchmark.daily["equity"]
    if not benchmark.trades.empty:
        benchmark_trades = benchmark.trades.copy()
        benchmark_trades["evaluation_window"] = name
        trades.append(benchmark_trades)
    return (
        pd.DataFrame(metrics),
        pd.DataFrame(equity).sort_index().ffill(),
        pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(),
    )


def run_research(
    *,
    config_path: str | Path = "configs/research.yaml",
    universe_path: str | Path = "configs/universe_kr_largecap.yaml",
    refresh_data: bool = False,
) -> dict[str, object]:
    config = load_research_config(config_path)
    universe = load_universe(universe_path)
    if config.benchmark_ticker != universe.benchmark.ticker:
        raise ValueError("Research benchmark does not match the universe benchmark")
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    fetched = YahooChartProvider().fetch(
        universe,
        config.start_date,
        config.end_date,
        refresh=refresh_data,
    )
    quality = validate_bars(
        fetched.bars,
        [security.ticker for security in universe.all_securities],
        min_rows_per_ticker=750,
        excluded_sessions=json.loads(
            fetched.metadata_path.read_text(encoding="utf-8")
        ).get("excluded_source_wide_sessions"),
    )
    quality.write_json(output_dir / "data_quality.json")
    if quality.blocking:
        raise ValueError(
            f"Market data failed blocking quality checks; see {output_dir / 'data_quality.json'}"
        )

    strategies = build_default_strategies()
    strategy_signals = {
        strategy.name: strategy.generate(fetched.bars, universe.trading_tickers)
        for strategy in strategies
    }
    candidate_panel = rule_candidate_panel(strategy_signals)
    rule_ensemble = build_rule_ensemble(
        strategy_signals,
        max_gross=config.portfolio.max_gross_exposure,
        max_position=config.portfolio.max_position_weight,
        max_positions=config.portfolio.max_positions,
    )
    candidate_panel["base_rule_weight"] = rule_ensemble.stack(future_stack=True)

    features = build_feature_panel(
        fetched.bars,
        universe.trading_tickers,
        universe.benchmark.ticker,
    )
    labeled = add_weekly_rebalance_labels(
        features,
        fetched.bars,
        universe.trading_tickers,
        universe.benchmark.ticker,
        cost_buffer=config.ml.label_cost_buffer,
    ).join(candidate_panel, how="left")
    labeled[["candidate_score", "rule_vote_count", "base_rule_weight"]] = labeled[
        ["candidate_score", "rule_vote_count", "base_rule_weight"]
    ].fillna(0.0)
    walk_forward = WalkForwardTrainer(config.ml, config.random_seed).run(labeled)
    walk_forward.predictions.to_parquet(output_dir / "ml_oos_predictions.parquet")
    pd.DataFrame([asdict(fold) for fold in walk_forward.folds]).to_csv(
        output_dir / "ml_folds.csv",
        index=False,
    )

    ml_weights = ml_meta_weights(
        rule_ensemble,
        walk_forward.predictions,
        probability_threshold=config.ml.probability_threshold,
        max_gross=config.portfolio.max_gross_exposure,
        max_position=config.portfolio.max_position_weight,
        max_positions=config.portfolio.max_positions,
    )
    all_signals = {
        **strategy_signals,
        "rule_ensemble": rule_ensemble,
        "ml_meta": ml_weights,
    }
    market_dates = fetched.bars.index.get_level_values("date").unique().sort_values()
    first_prediction = walk_forward.predictions.index.get_level_values("date").min()
    all_oos_start = _window_start_after_signal(market_dates, first_prediction)
    frozen_signal_date = pd.Timestamp(walk_forward.frozen_test_start)
    frozen_test_start = _window_start_after_signal(market_dates, frozen_signal_date)
    observed_end = market_dates[-1]
    metrics_oos, equity_oos, trades_oos = _run_window(
        name="all_oos",
        start_date=all_oos_start,
        end_date=observed_end,
        bars=fetched.bars,
        universe=universe,
        config=config,
        cost_model=KoreaCostModel(config.costs),
        signals=all_signals,
    )
    metrics_frozen, equity_frozen, trades_frozen = _run_window(
        name="frozen_test",
        start_date=frozen_test_start,
        end_date=observed_end,
        bars=fetched.bars,
        universe=universe,
        config=config,
        cost_model=KoreaCostModel(config.costs),
        signals=all_signals,
    )
    metrics_oos.sort_values("sharpe", ascending=False).to_csv(
        output_dir / "strategy_metrics_all_oos.csv",
        index=False,
    )
    metrics_frozen.sort_values("sharpe", ascending=False).to_csv(
        output_dir / "strategy_metrics_frozen_test.csv",
        index=False,
    )
    equity_oos.to_parquet(output_dir / "equity_curves_all_oos.parquet")
    equity_frozen.to_parquet(output_dir / "equity_curves_frozen_test.parquet")
    pd.concat([trades_oos, trades_frozen], ignore_index=True).to_parquet(
        output_dir / "trades.parquet",
        index=False,
    )
    plot_equity_curves(equity_frozen, output_dir / "equity_curves.png")
    plot_risk_return(metrics_frozen, output_dir / "risk_return.png")
    write_research_report(
        output_dir / "report.md",
        metrics_oos=metrics_oos,
        metrics_frozen_test=metrics_frozen,
        ml_metrics=walk_forward.metrics,
        quality=quality.to_dict(),
        observed_start=quality.observed_start,
        observed_end=quality.observed_end,
        frozen_test_start=walk_forward.frozen_test_start,
        source_metadata_path=fetched.metadata_path,
    )
    frozen_ml = walk_forward.metrics["frozen_test"]
    rule_ensemble_sharpe = float(
        metrics_frozen.loc[
            metrics_frozen["strategy"] == "rule_ensemble",
            "sharpe",
        ].iloc[0]
    )
    ml_meta_sharpe = float(
        metrics_frozen.loc[
            metrics_frozen["strategy"] == "ml_meta",
            "sharpe",
        ].iloc[0]
    )
    quantitative_gate_passed = bool(
        frozen_ml.get("roc_auc") is not None
        and float(frozen_ml["roc_auc"]) >= 0.55
        and frozen_ml.get("mean_daily_rank_ic") is not None
        and float(frozen_ml["mean_daily_rank_ic"]) >= 0.02
        and ml_meta_sharpe > rule_ensemble_sharpe
    )
    # This historical window was inspected while implementation defects were fixed,
    # so it cannot serve as an epistemically untouched final promotion gate.
    evaluation_is_untouched = False
    ml_promotion_passed = quantitative_gate_passed and evaluation_is_untouched
    summary: dict[str, object] = {
        "data": {
            "observed_start": quality.observed_start,
            "observed_end": quality.observed_end,
            "quality_status": quality.status,
            "cache_path": str(fetched.cache_path),
            "metadata_path": str(fetched.metadata_path),
        },
        "evaluation": {
            "all_oos_start": all_oos_start.date().isoformat(),
            "frozen_test_start": frozen_test_start.date().isoformat(),
            "end": observed_end.date().isoformat(),
        },
        "ml_metrics": walk_forward.metrics,
        "ml_promotion": {
            "status": "pass" if ml_promotion_passed else "rejected_research_only",
            "quantitative_gate_passed": quantitative_gate_passed,
            "evaluation_is_untouched": evaluation_is_untouched,
            "criteria": {
                "frozen_test_roc_auc_min": 0.55,
                "frozen_test_mean_daily_rank_ic_min": 0.02,
                "net_sharpe_must_exceed": "rule_ensemble",
                "requires_new_untouched_shadow_window": True,
            },
        },
        "metrics_all_oos": metrics_oos.to_dict(orient="records"),
        "metrics_frozen_test": metrics_frozen.to_dict(orient="records"),
        "artifacts": {
            "report": str(output_dir / "report.md"),
            "data_quality": str(output_dir / "data_quality.json"),
            "equity_chart": str(output_dir / "equity_curves.png"),
            "risk_return_chart": str(output_dir / "risk_return.png"),
            "model": str(walk_forward.model_path),
        },
    }
    write_summary_json(output_dir / "summary.json", summary)
    return summary
