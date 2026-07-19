"""Reproducible five-year and one-year legacy Turtle scorecard."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from krx_ai_trader.backtest.costs import KoreaCostModel
from krx_ai_trader.config import load_research_config, load_universe
from krx_ai_trader.data import YahooChartProvider, validate_bars
from krx_ai_trader.legacy_turtle import (
    LEGACY_COMMIT,
    RUNBOOK_TICKERS,
    LegacyTurtleConfig,
    LegacyTurtleResult,
    LegacyTurtleSimulator,
    performance_scorecard,
    simulate_benchmark,
)

INITIAL_CAPITAL_KRW = 10_000_000.0


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    return value


def _first_session_on_or_after(
    dates: pd.DatetimeIndex,
    anchor: pd.Timestamp,
) -> pd.Timestamp:
    position = int(dates.searchsorted(anchor, side="left"))
    if position >= len(dates):
        raise ValueError(f"No session exists on or after {anchor.date()}")
    return pd.Timestamp(dates[position])


def _raw_price_view(bars: pd.DataFrame) -> pd.DataFrame:
    """Return the unadjusted OHLC view requested by the legacy KIS code."""

    required = {"raw_open", "raw_high", "raw_low", "raw_close"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(
            "Raw-price sensitivity requires strict raw OHLC columns: "
            f"{sorted(missing)}"
        )
    raw = bars.copy()
    for field in ("open", "high", "low", "close"):
        raw[field] = pd.to_numeric(
            raw[f"raw_{field}"],
            errors="coerce",
        )
    return raw


def _plot_equity(
    result_sets: dict[str, list[LegacyTurtleResult]],
    path: Path,
) -> None:
    palette = {
        "legacy_fixed_30": "#2456A6",
        "legacy_as_written_30": "#D08A00",
        "legacy_fixed_8_runbook": "#B34F73",
        "benchmark_kodex200": "#4D5358",
    }
    fig, axes = plt.subplots(2, 1, figsize=(13, 10), sharex=False)
    for axis, (window, results) in zip(axes, result_sets.items(), strict=True):
        for result in results:
            indexed = (
                result.daily["equity"]
                .div(result.initial_capital_krw)
                .mul(100)
            )
            axis.plot(
                indexed.index,
                indexed,
                label=result.name,
                color=palette[result.name],
                linewidth=2.1 if result.name != "benchmark_kodex200" else 1.8,
                linestyle="--" if result.name == "benchmark_kodex200" else "-",
            )
        axis.axhline(100, color="#A9ADB2", linewidth=0.8)
        axis.set_title(
            "Legacy Turtle and KODEX 200 equity index — "
            + ("five-year fresh start" if window == "5y_fresh" else "one-year fresh start")
        )
        axis.set_ylabel("Equity index (start = 100)")
        axis.grid(color="#D9DDE2", alpha=0.55, linewidth=0.7)
        axis.legend(loc="upper left", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_drawdown(
    result_sets: dict[str, list[LegacyTurtleResult]],
    path: Path,
) -> None:
    palette = {
        "legacy_fixed_30": "#2456A6",
        "legacy_as_written_30": "#D08A00",
        "legacy_fixed_8_runbook": "#B34F73",
        "benchmark_kodex200": "#4D5358",
    }
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=False)
    for axis, (window, results) in zip(axes, result_sets.items(), strict=True):
        for result in results:
            equity = pd.concat(
                [
                    pd.Series(
                        [result.initial_capital_krw],
                        index=[result.evaluation_start - pd.Timedelta(days=1)],
                    ),
                    result.daily["equity"],
                ]
            )
            drawdown = equity.div(equity.cummax()).sub(1).iloc[1:]
            axis.plot(
                drawdown.index,
                drawdown,
                label=result.name,
                color=palette[result.name],
                linewidth=1.8,
                linestyle="--" if result.name == "benchmark_kodex200" else "-",
            )
        axis.axhline(0, color="#A9ADB2", linewidth=0.8)
        axis.set_title(
            "Drawdown from prior equity peak — "
            + ("five-year fresh start" if window == "5y_fresh" else "one-year fresh start")
        )
        axis.set_ylabel("Drawdown")
        axis.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda value, _: f"{value:.0%}")
        )
        axis.grid(color="#D9DDE2", alpha=0.55, linewidth=0.7)
        axis.legend(loc="lower left", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _write_markdown_report(
    path: Path,
    scorecard: pd.DataFrame,
    *,
    observed_start: pd.Timestamp,
    observed_end: pd.Timestamp,
    quality_status: str,
    analysis_disposition: str,
    repaired_rows: int,
    excluded_sessions: list[str],
) -> None:
    five = scorecard.loc[scorecard["window"] == "5y_fresh"].copy()
    one = scorecard.loc[scorecard["window"] == "1y_fresh"].copy()
    raw_sensitivity = scorecard.loc[
        scorecard["window"].isin(
            {
                "5y_fresh_kis_raw",
                "1y_fresh_kis_raw",
            }
        )
    ].copy()
    display_columns = [
        "strategy",
        "total_return",
        "cagr",
        "sharpe",
        "max_drawdown",
        "average_gross_exposure",
        "closed_trades",
        "closed_trade_win_rate",
        "entry_cash_cap_breaches",
        "max_entry_cash_fraction",
        "total_cost_krw",
    ]

    def formatted(
        rows: pd.DataFrame,
        *,
        include_window: bool = False,
    ) -> str:
        columns = (
            ["window", *display_columns]
            if include_window
            else display_columns
        )
        table = rows[columns].copy()
        for column in (
            "total_return",
            "cagr",
            "max_drawdown",
            "average_gross_exposure",
            "closed_trade_win_rate",
            "max_entry_cash_fraction",
        ):
            table[column] = table[column].map(
                lambda value: "—" if pd.isna(value) else f"{value:.2%}"
            )
        table["sharpe"] = table["sharpe"].map(
            lambda value: "—" if pd.isna(value) else f"{value:.2f}"
        )
        table["entry_cash_cap_breaches"] = table[
            "entry_cash_cap_breaches"
        ].map(
            lambda value: "—" if pd.isna(value) else f"{int(value):,}"
        )
        table["total_cost_krw"] = table["total_cost_krw"].map(
            lambda value: f"₩{value:,.0f}"
        )
        return table.to_markdown(index=False)

    fixed_five = five.loc[five["strategy"] == "legacy_fixed_30"].iloc[0]
    literal_five = five.loc[
        five["strategy"] == "legacy_as_written_30"
    ].iloc[0]
    fixed_one = one.loc[one["strategy"] == "legacy_fixed_30"].iloc[0]
    benchmark_five = five.loc[
        five["strategy"] == "benchmark_kodex200"
    ].iloc[0]
    report = f"""# 기존 TurtleTrader를 그대로 돌렸다면: 5년·1년 성적표

## 결론

- 보유종목 감시 버그만 고친 30종목 버전은 최근 5년 총수익
  **{fixed_five['total_return']:.2%}**, CAGR **{fixed_five['cagr']:.2%}**,
  Sharpe **{fixed_five['sharpe']:.2f}**, 최대낙폭
  **{fixed_five['max_drawdown']:.2%}**였다.
- 최근 1년을 현금에서 새로 시작하면 총수익 **{fixed_one['total_return']:.2%}**,
  Sharpe **{fixed_one['sharpe']:.2f}**였다.
- 코드의 일일 종목교체 버그까지 보존한 5년 결과는 총수익
  **{literal_five['total_return']:.2%}**다. 이 값은 전략 우열보다
  워치리스트에서 빠진 보유종목을 더 이상 손절·청산하지 않은 영향이다.
- 같은 5년 KODEX 200 매수보유 총수익은
  **{benchmark_five['total_return']:.2%}**였다.

## 재구성한 실제 규칙

- legacy commit: `{LEGACY_COMMIT}`
- 20거래일 고가를 장중 돌파하면 시장가 매수
- 직전 20거래일 저가 또는 상향-only `2 × ATR14` stop에서 청산
- ATR14는 직전 13개 완료 TR과 결정론적 장중 경로의 현재 부분봉 TR로 계산
- 가용현금의 1% 위험예산, 종목당 가용현금 10% 목표상한, 최대 4종목
- 원본의 최소 1주 규칙이 목표상한보다 우선해 고가주는 10%를 초과할 수 있음
- 매일 20일 고점에 가까운 종목이 앞서는 동적 워치리스트
- 선언만 된 55일 System 2와 피라미딩은 제외
- 시작자금 ₩{INITIAL_CAPITAL_KRW:,.0f}; 수수료·슬리피지·연도별 매도세 반영

## 최근 5년 fresh-start

{formatted(five)}

![5년·1년 자산곡선](equity_curves.png)

## 최근 1년 fresh-start

{formatted(one)}

![5년·1년 낙폭](drawdowns.png)

## 원본 KIS 원주가 요청의 민감도

원본 `kis_api.js`는 `fid_org_adj_prc=1`, 즉 원주가를 요청한다. 아래 표는
strict 데이터의 원시 OHLC로 같은 규칙을 다시 계산한 **가격기준 민감도**다.
현금배당 지급일과 분할·합병의 실제 수량 원장이 없으므로 경제적 총수익이 아니라,
원본 코드가 보던 채널·ATR 가격축의 차이를 확인하는 보조 결과로만 사용한다.

{formatted(raw_sensitivity, include_window=True)}

## 해석

`legacy_fixed_30`이 의도된 전략에 가장 가까운 주 결과다. 신규 진입 후보만
매일 바꾸고, 이미 산 포지션은 실제 청산 때까지 계속 감시한다.
`legacy_as_written_30`은 기존 JavaScript의 `stockCodes` 교체 동작을 그대로
보존해 목록에서 빠진 보유종목을 방치한다. `legacy_fixed_8_runbook`은
`실행방법.md`에 적힌 터틀 전용 8종목 예시를 적용한 설정 민감도다.

## 데이터와 한계

- 시장 데이터: {observed_start.date()} ~ {observed_end.date()}
- 자동 품질판정: `{quality_status}`
- 연구 결과 공유 판정: `{analysis_disposition}`
- Naver 보완 행: {repaired_rows:,}
- 공통 제외 거래일: {excluded_sessions}
- 일봉만으로 1분 단위의 돌파·고가·저가 순서를 알 수 없어, 상승봉은
  `시가→저가→고가→종가`, 하락봉은 `시가→고가→저가→종가`로 근사했다.
- 오늘 고가로 강화된 트레일링 stop은 다음 거래일부터 유효하게 해
  고가 이후 저가 순서를 임의로 유리하게 사용하지 않았다.
- 현재 생존 종목 목록이라 상장폐지·과거 구성종목이 빠지는 생존편향이 있다.
- 수정주가를 총수익 가격 근사로 사용했으며, 실제 호가·부분체결·VI는 없다.
- 기말 보유분은 종가 평가하고 강제매도 비용은 차감하지 않았다.
"""
    path.write_text(report, encoding="utf-8")


def run_legacy_turtle_research(
    *,
    refresh_data: bool = False,
    output_dir: str | Path = "artifacts/legacy_turtle",
    universe_path: str | Path = "configs/universe_legacy_turtle.yaml",
    research_config_path: str | Path = "configs/research.yaml",
) -> dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    universe = load_universe(universe_path)
    research_config = load_research_config(research_config_path)
    cost_model = KoreaCostModel(research_config.costs)

    requested_end = date.today()
    warmup_start = (
        pd.Timestamp(requested_end) - pd.DateOffset(years=5, months=5)
    ).date()
    fetched = YahooChartProvider(cache_dir="data/legacy_turtle_cache").fetch(
        universe,
        warmup_start,
        requested_end,
        refresh=refresh_data,
    )
    metadata = json.loads(fetched.metadata_path.read_text(encoding="utf-8"))
    expected_tickers = [
        security.ticker for security in universe.all_securities
    ]
    quality = validate_bars(
        fetched.bars,
        expected_tickers,
        min_rows_per_ticker=1_200,
        excluded_sessions=metadata.get("excluded_source_wide_sessions"),
    )
    fatal_issues = [
        issue
        for issue in quality.issues
        if issue.severity == "critical"
        or (
            issue.severity == "high"
            and issue.check != "internal_session_completeness"
        )
    ]
    quality_payload = quality.to_dict()
    quality_payload["legacy_analysis_blocking"] = bool(fatal_issues)
    quality_payload["quality_interpretation"] = (
        "Internal per-ticker gaps may represent genuine KRX suspensions, but that "
        "has not been proven against an official calendar. They remain visible and "
        "the automated status stays needs_revision. They are non-blocking only for "
        "this research simulation because it carries the last valuation and forbids "
        "trading on missing bars."
    )
    (output / "data_quality.json").write_text(
        json.dumps(_json_safe(quality_payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if fatal_issues:
        raise ValueError(
            "Legacy market data failed fatal quality checks; "
            f"see {output / 'data_quality.json'}"
        )

    benchmark_dates = (
        fetched.bars.xs(universe.benchmark.ticker, level="ticker")
        .index.unique()
        .sort_values()
    )
    observed_end = pd.Timestamp(benchmark_dates[-1])
    observed_start = pd.Timestamp(benchmark_dates[0])
    five_start = _first_session_on_or_after(
        benchmark_dates,
        observed_end - pd.DateOffset(years=5),
    )
    one_start = _first_session_on_or_after(
        benchmark_dates,
        observed_end - pd.DateOffset(years=1),
    )

    base_config = LegacyTurtleConfig(monitor_incumbents=True)
    literal_config = replace(base_config, monitor_incumbents=False)
    market_by_ticker = universe.market_by_ticker
    simulator_fixed = LegacyTurtleSimulator(
        base_config,
        cost_model,
        initial_capital_krw=INITIAL_CAPITAL_KRW,
        market_by_ticker=market_by_ticker,
    )
    simulator_literal = LegacyTurtleSimulator(
        literal_config,
        cost_model,
        initial_capital_krw=INITIAL_CAPITAL_KRW,
        market_by_ticker=market_by_ticker,
    )
    tickers_30 = universe.trading_tickers
    tickers_8 = list(RUNBOOK_TICKERS)

    result_sets: dict[str, list[LegacyTurtleResult]] = {}
    for window, start in (("5y_fresh", five_start), ("1y_fresh", one_start)):
        result_sets[window] = [
            simulator_fixed.run(
                "legacy_fixed_30",
                fetched.bars,
                tickers_30,
                start_date=start,
                end_date=observed_end,
            ),
            simulator_literal.run(
                "legacy_as_written_30",
                fetched.bars,
                tickers_30,
                start_date=start,
                end_date=observed_end,
            ),
            simulator_fixed.run(
                "legacy_fixed_8_runbook",
                fetched.bars,
                tickers_8,
                start_date=start,
                end_date=observed_end,
            ),
            simulate_benchmark(
                fetched.bars,
                universe.benchmark.ticker,
                cost_model,
                initial_capital_krw=INITIAL_CAPITAL_KRW,
                start_date=start,
                end_date=observed_end,
            ),
        ]

    raw_bars = _raw_price_view(fetched.bars)
    raw_result_sets: dict[str, list[LegacyTurtleResult]] = {}
    for window, start in (
        ("5y_fresh_kis_raw", five_start),
        ("1y_fresh_kis_raw", one_start),
    ):
        raw_fixed = simulator_fixed.run(
            "legacy_fixed_30_kis_raw",
            raw_bars,
            tickers_30,
            start_date=start,
            end_date=observed_end,
        )
        raw_fixed = replace(
            raw_fixed,
            assumptions=(
                *raw_fixed.assumptions[1:],
                "Signals and fills use strict unadjusted OHLC because the legacy "
                "KIS request set fid_org_adj_prc=1.",
                "Cash dividends and broker-side corporate-action quantity changes "
                "are not reconstructed; this is a price-basis sensitivity.",
            ),
        )
        raw_benchmark = simulate_benchmark(
            raw_bars,
            universe.benchmark.ticker,
            cost_model,
            initial_capital_krw=INITIAL_CAPITAL_KRW,
            start_date=start,
            end_date=observed_end,
        )
        raw_benchmark = replace(
            raw_benchmark,
            assumptions=(
                "KODEX 200 uses unadjusted OHLC for the raw-price sensitivity.",
                "ETF cash distributions are not credited, so this is not a "
                "buy-and-hold total-return benchmark.",
                "No terminal liquidation is imposed.",
            ),
        )
        raw_result_sets[window] = [raw_fixed, raw_benchmark]

    score_rows: list[dict[str, object]] = []
    for window, results in result_sets.items():
        for result in results:
            row = performance_scorecard(result, window_label=window)
            row["price_basis"] = "adjusted_total_return_proxy"
            score_rows.append(row)
    for window, results in raw_result_sets.items():
        for result in results:
            row = performance_scorecard(result, window_label=window)
            row["price_basis"] = "kis_original_raw_price_sensitivity"
            score_rows.append(row)

    fixed_five = result_sets["5y_fresh"][0]
    benchmark_five = result_sets["5y_fresh"][-1]
    fixed_carry = performance_scorecard(
        fixed_five,
        start_date=one_start,
        end_date=observed_end,
        window_label="1y_carry",
    )
    fixed_carry["price_basis"] = "adjusted_total_return_proxy"
    benchmark_carry = performance_scorecard(
        benchmark_five,
        start_date=one_start,
        end_date=observed_end,
        window_label="1y_carry",
    )
    benchmark_carry["price_basis"] = "adjusted_total_return_proxy"
    score_rows.extend([fixed_carry, benchmark_carry])
    scorecard = pd.DataFrame(score_rows)
    benchmark_return = (
        scorecard.loc[
            scorecard["strategy"] == "benchmark_kodex200",
            ["window", "total_return"],
        ]
        .drop_duplicates("window")
        .set_index("window")["total_return"]
    )
    scorecard["benchmark_total_return"] = scorecard["window"].map(
        benchmark_return
    )
    scorecard["excess_total_return_vs_benchmark"] = (
        scorecard["total_return"] - scorecard["benchmark_total_return"]
    )
    scorecard.to_csv(output / "scorecard.csv", index=False)

    daily_frames: list[pd.DataFrame] = []
    trade_frames: list[pd.DataFrame] = []
    position_frames: list[pd.DataFrame] = []
    output_result_sets = {**result_sets, **raw_result_sets}
    for window, results in output_result_sets.items():
        for result in results:
            daily = result.daily.reset_index()
            daily["window"] = window
            daily["strategy"] = result.name
            daily["price_basis"] = (
                "kis_original_raw_price_sensitivity"
                if window.endswith("_kis_raw")
                else "adjusted_total_return_proxy"
            )
            daily_frames.append(daily)
            if not result.trades.empty:
                trades = result.trades.copy()
                trades["window"] = window
                trades["strategy"] = result.name
                trades["price_basis"] = daily["price_basis"].iloc[0]
                trade_frames.append(trades)
            if not result.final_positions.empty:
                positions = result.final_positions.copy()
                positions["window"] = window
                positions["strategy"] = result.name
                positions["price_basis"] = daily["price_basis"].iloc[0]
                position_frames.append(positions)
    daily_output = pd.concat(daily_frames, ignore_index=True)
    trades_output = (
        pd.concat(trade_frames, ignore_index=True)
        if trade_frames
        else pd.DataFrame()
    )
    positions_output = (
        pd.concat(position_frames, ignore_index=True)
        if position_frames
        else pd.DataFrame()
    )
    daily_output.to_parquet(output / "daily_equity.parquet", index=False)
    trades_output.to_parquet(output / "trades.parquet", index=False)
    positions_output.to_csv(output / "open_positions.csv", index=False)

    _plot_equity(result_sets, output / "equity_curves.png")
    _plot_drawdown(result_sets, output / "drawdowns.png")
    analysis_disposition = (
        "share_with_caveats"
        if quality.issues
        else "ready"
    )
    _write_markdown_report(
        output / "report.md",
        scorecard,
        observed_start=observed_start,
        observed_end=observed_end,
        quality_status=quality.status,
        analysis_disposition=analysis_disposition,
        repaired_rows=int(metadata.get("repaired_from_naver_rows", 0)),
        excluded_sessions=metadata.get("excluded_source_wide_sessions", []),
    )

    summary: dict[str, object] = {
        "legacy_source": {
            "repository": "hypark5540/turtle-trading-automataion",
            "commit": LEGACY_COMMIT,
            "actual_env_available": False,
            "primary_universe_basis": (
                "checked-in .env.example 30-stock universe"
            ),
            "runbook_sensitivity_basis": (
                "실행방법.md Turtle-only 8-stock example"
            ),
        },
        "data": {
            "requested_start": warmup_start,
            "observed_start": observed_start,
            "observed_end": observed_end,
            "cache_path": fetched.cache_path.as_posix(),
            "metadata_path": fetched.metadata_path.as_posix(),
            "quality_status": quality.status,
            "analysis_disposition": analysis_disposition,
            "legacy_analysis_blocking": bool(fatal_issues),
            "repaired_from_naver_rows": int(
                metadata.get("repaired_from_naver_rows", 0)
            ),
            "excluded_source_wide_sessions": metadata.get(
                "excluded_source_wide_sessions",
                [],
            ),
            "source_audit_path": metadata.get("source_audit_path"),
            "source_audit": metadata.get("source_audit", {}),
        },
        "windows": {
            "five_year_fresh": {
                "start": five_start,
                "end": observed_end,
            },
            "one_year_fresh": {
                "start": one_start,
                "end": observed_end,
            },
            "one_year_carry": {
                "start": one_start,
                "end": observed_end,
                "source_state": "legacy_fixed_30 five-year continuous run",
            },
        },
        "initial_capital_krw": INITIAL_CAPITAL_KRW,
        "parameters": asdict(base_config),
        "execution_assumptions": list(fixed_five.assumptions),
        "raw_price_sensitivity_assumptions": list(
            raw_result_sets["5y_fresh_kis_raw"][0].assumptions
        ),
        "scorecard": scorecard.to_dict(orient="records"),
        "artifacts": {
            "scorecard_csv": (output / "scorecard.csv").as_posix(),
            "daily_equity_parquet": (
                output / "daily_equity.parquet"
            ).as_posix(),
            "trades_parquet": (output / "trades.parquet").as_posix(),
            "open_positions_csv": (
                output / "open_positions.csv"
            ).as_posix(),
            "data_quality_json": (
                output / "data_quality.json"
            ).as_posix(),
            "source_audit_parquet": (
                fetched.audit_path.as_posix()
                if fetched.audit_path is not None
                else None
            ),
            "report_markdown": (output / "report.md").as_posix(),
            "equity_chart": (output / "equity_curves.png").as_posix(),
            "drawdown_chart": (output / "drawdowns.png").as_posix(),
        },
    }
    (output / "summary.json").write_text(
        json.dumps(_json_safe(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return _json_safe(summary)
