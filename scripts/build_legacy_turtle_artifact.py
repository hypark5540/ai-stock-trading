from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/legacy_turtle"
OUTPUT = ARTIFACTS / "artifact.json"

STRATEGY_LABELS = {
    "legacy_fixed_30": "의도 규칙 30종목",
    "legacy_as_written_30": "원본 버그 보존 30종목",
    "legacy_fixed_8_runbook": "실행문서 8종목",
    "benchmark_kodex200": "KODEX 200",
}
CHART_STRATEGY_LABELS = {
    "legacy_fixed_30": "의도 30",
    "legacy_as_written_30": "원본 버그",
    "legacy_fixed_8_runbook": "문서 8",
    "benchmark_kodex200": "KODEX 200",
}
WINDOW_LABELS = {
    "5y_fresh": "5년 fresh-start",
    "1y_fresh": "1년 fresh-start",
    "1y_carry": "마지막 1년 carry-state",
}


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    clean = frame.replace({np.nan: None, np.inf: None, -np.inf: None})
    return clean.to_dict(orient="records")


def _score_row(
    scorecard: pd.DataFrame,
    window: str,
    strategy: str,
) -> pd.Series:
    matches = scorecard.loc[
        scorecard["window"].eq(window) & scorecard["strategy"].eq(strategy)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one scorecard row for {window}/{strategy}")
    return matches.iloc[0]


def _equity_dataset(
    daily: pd.DataFrame,
    window: str,
    *,
    monthly: bool,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for strategy, group in daily.loc[daily["window"].eq(window)].groupby("strategy"):
        path = group.copy().sort_values("date")
        path["date"] = pd.to_datetime(path["date"])
        path = path.set_index("date")
        start_equity = 10_000_000.0
        equity_with_anchor = np.r_[start_equity, path["equity"].to_numpy()]
        path["drawdown"] = (
            equity_with_anchor / np.maximum.accumulate(equity_with_anchor) - 1
        )[1:]
        if monthly:
            original_end = path.index[-1]
            sampled = path.resample("ME").last().dropna(subset=["equity"])
            if sampled.empty or sampled.index[-1] != original_end:
                sampled = pd.concat([sampled, path.loc[[original_end]]])
            path = sampled[~sampled.index.duplicated(keep="last")].sort_index()
        path["equity_index"] = path["equity"] / start_equity * 100
        path["cash_ratio"] = path["cash"] / path["equity"]
        path["strategy"] = strategy
        path["strategy_label"] = CHART_STRATEGY_LABELS[strategy]
        path["date"] = path.index.strftime("%Y-%m-%d")
        rows.append(
            path[
                [
                    "date",
                    "strategy",
                    "strategy_label",
                    "equity_index",
                    "drawdown",
                    "gross_exposure",
                    "cash_ratio",
                    "position_count",
                ]
            ].reset_index(drop=True)
        )
    return pd.concat(rows, ignore_index=True).sort_values(
        ["date", "strategy"]
    )


def main() -> None:
    summary = json.loads((ARTIFACTS / "summary.json").read_text(encoding="utf-8"))
    scorecard = pd.read_csv(ARTIFACTS / "scorecard.csv")
    daily = pd.read_parquet(ARTIFACTS / "daily_equity.parquet")

    fixed_five = _score_row(scorecard, "5y_fresh", "legacy_fixed_30")
    fixed_one = _score_row(scorecard, "1y_fresh", "legacy_fixed_30")
    fixed_carry = _score_row(scorecard, "1y_carry", "legacy_fixed_30")
    literal_five = _score_row(scorecard, "5y_fresh", "legacy_as_written_30")
    literal_one = _score_row(scorecard, "1y_fresh", "legacy_as_written_30")
    fixed_eight_five = _score_row(
        scorecard,
        "5y_fresh",
        "legacy_fixed_8_runbook",
    )
    benchmark_five = _score_row(scorecard, "5y_fresh", "benchmark_kodex200")
    benchmark_one = _score_row(scorecard, "1y_fresh", "benchmark_kodex200")

    headline = pd.DataFrame(
        [
            {
                "fixed_5y_return": fixed_five["total_return"],
                "fixed_5y_excess": fixed_five[
                    "excess_total_return_vs_benchmark"
                ],
                "fixed_5y_drawdown": fixed_five["max_drawdown"],
                "fixed_5y_exposure": fixed_five["average_gross_exposure"],
                "fixed_1y_return": fixed_one["total_return"],
                "fixed_1y_excess": fixed_one[
                    "excess_total_return_vs_benchmark"
                ],
                "fixed_1y_carry_return": fixed_carry["total_return"],
                "benchmark_5y_return": benchmark_five["total_return"],
                "literal_5y_return": literal_five["total_return"],
                "literal_ignored_position_days": literal_five[
                    "ignored_position_days"
                ],
            }
        ]
    )

    scorecard_rows = scorecard.copy()
    scorecard_rows["strategy_label"] = scorecard_rows["strategy"].map(
        STRATEGY_LABELS
    )
    scorecard_rows["window_label"] = scorecard_rows["window"].map(WINDOW_LABELS)
    strategy_order = {
        "legacy_fixed_30": 1,
        "legacy_as_written_30": 2,
        "legacy_fixed_8_runbook": 3,
        "benchmark_kodex200": 4,
    }
    window_order = {"5y_fresh": 1, "1y_fresh": 2, "1y_carry": 3}
    scorecard_rows["sort_order"] = (
        scorecard_rows["window"].map(window_order) * 10
        + scorecard_rows["strategy"].map(strategy_order)
    )
    scorecard_rows["total_cost_krw"] = scorecard_rows[
        "total_cost_krw"
    ].round(0)

    equity_five = _equity_dataset(daily, "5y_fresh", monthly=True)
    equity_one = _equity_dataset(daily, "1y_fresh", monthly=False)
    fresh_scorecard = scorecard_rows.loc[
        scorecard_rows["window"].isin(["5y_fresh", "1y_fresh"])
    ].sort_values("sort_order")
    headline.to_csv(ARTIFACTS / "artifact_headline.csv", index=False)
    fresh_scorecard.to_csv(
        ARTIFACTS / "artifact_fresh_scorecard.csv",
        index=False,
    )
    equity_five.to_csv(
        ARTIFACTS / "artifact_equity_5y_monthly.csv",
        index=False,
    )
    equity_one.to_csv(
        ARTIFACTS / "artifact_equity_1y_daily.csv",
        index=False,
    )
    generated_at = datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
    title = "기존 TurtleTrader 5년·1년 성적표"

    scorecard_source = {
        "id": "legacy_scorecard",
        "label": "Legacy Turtle 성과 집계",
        "path": "artifacts/legacy_turtle/scorecard.csv",
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": (
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle/scorecard.csv', header = true)"
            ),
            "description": (
                "저장된 일별 자산·거래 원장에서 5년, 1년 fresh-start와 "
                "1년 carry-state 성과를 집계했다."
            ),
            "executed_at": generated_at,
            "tables_used": [
                "artifacts/legacy_turtle/scorecard.csv",
                "artifacts/legacy_turtle/daily_equity.parquet",
                "artifacts/legacy_turtle/trades.parquet",
            ],
            "filters": [
                "5년: 2021-07-16~2026-07-16",
                "1년: 2025-07-16~2026-07-16",
                "시작자금: KRW 10,000,000",
            ],
                "metric_definitions": [
                "총수익 = 기말 순자산 / 기초 순자산 - 1",
                "CAGR = (기말 순자산 / 기초 순자산)^(365.25/경과일수) - 1",
                "Sharpe = 일평균 순수익×252 / (일수익률 표준편차×sqrt(252)); 무위험수익률 0",
                "최대낙폭 = 기초자금 앵커를 포함한 자산곡선의 직전 고점 대비 최저 하락률",
                "비용 = 매수·매도 수수료 1.5bp + 슬리피지 5bp/side + 유효일자별 매도세",
            ],
        },
    }
    headline_source = {
        "id": "legacy_headline",
        "label": "Legacy Turtle 핵심 지표",
        "path": "artifacts/legacy_turtle/artifact_headline.csv",
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": (
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle/artifact_headline.csv', header = true)"
            ),
            "description": "검증된 scorecard에서 보고서 KPI 필드만 추출했다.",
            "executed_at": generated_at,
            "tables_used": [
                "artifacts/legacy_turtle/artifact_headline.csv",
                "artifacts/legacy_turtle/scorecard.csv",
            ],
            "filters": [
                "legacy_fixed_30 5년·1년",
                "legacy_as_written_30 5년 감시 누락",
            ],
            "metric_definitions": scorecard_source["query"][
                "metric_definitions"
            ],
        },
    }
    equity_five_source = {
        "id": "legacy_equity_5y",
        "label": "5년 월말 자산곡선",
        "path": "artifacts/legacy_turtle/artifact_equity_5y_monthly.csv",
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": (
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle/artifact_equity_5y_monthly.csv', "
                "header = true) ORDER BY date, strategy"
            ),
            "description": (
                "5년 일별 순자산을 월말과 최종일로 축약한 검증용 "
                "자산지수·낙폭·노출 표다."
            ),
            "executed_at": generated_at,
            "tables_used": [
                "artifacts/legacy_turtle/artifact_equity_5y_monthly.csv",
                "artifacts/legacy_turtle/daily_equity.parquet",
            ],
            "filters": ["window = '5y_fresh'"],
            "metric_definitions": [
                "자산지수 = 일별 순자산 / KRW 10,000,000 × 100",
                "낙폭 = 기초자금 앵커 포함 직전 순자산 고점 대비 하락률",
                "총노출 = 보유종목 평가액 / 순자산",
            ],
        },
    }
    equity_one_source = {
        "id": "legacy_equity_1y",
        "label": "1년 일별 자산곡선",
        "path": "artifacts/legacy_turtle/artifact_equity_1y_daily.csv",
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": (
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle/artifact_equity_1y_daily.csv', "
                "header = true) ORDER BY date, strategy"
            ),
            "description": (
                "1년 fresh-start의 일별 자산지수·낙폭·노출·현금비중 표다."
            ),
            "executed_at": generated_at,
            "tables_used": [
                "artifacts/legacy_turtle/artifact_equity_1y_daily.csv",
                "artifacts/legacy_turtle/daily_equity.parquet",
            ],
            "filters": ["window = '1y_fresh'"],
            "metric_definitions": [
                "자산지수 = 일별 순자산 / KRW 10,000,000 × 100",
                "낙폭 = 기초자금 앵커 포함 직전 순자산 고점 대비 하락률",
                "현금비중 = 현금 / 순자산",
            ],
        },
    }
    code_source = {
        "id": "legacy_strategy_code",
        "label": "Legacy TurtleTrader 원본 코드",
        "href": (
            "https://github.com/hypark5540/turtle-trading-automataion/"
            f"blob/{summary['legacy_source']['commit']}/turtle_trader.js"
        ),
        "query": {
            "engine": "source-code-audit",
            "description": (
                "실제 실행 경로의 진입·청산·ATR·포지션 크기와 동적 "
                "워치리스트 동작을 코드에서 재구성했다."
            ),
            "executed_at": generated_at,
            "filters": [
                f"legacy commit {summary['legacy_source']['commit']}",
                "server.js → TradingManager → TurtleTrader 실행 경로",
            ],
            "metric_definitions": [
                "진입: 직전 20거래일 고가 초과",
                "청산: 직전 20거래일 저가 또는 상향-only 2×ATR14 stop",
                (
                    "크기: 가용현금 1% 위험예산, 종목당 가용현금 10% "
                    "목표상한, 최소 1주 우선, 최대 4종목"
                ),
            ],
        },
    }
    market_source = {
        "id": "market_data",
        "label": "Yahoo 수정 OHLCV + Naver 보완",
        "path": summary["data"]["cache_path"],
        "query": {
            "engine": "Yahoo chart API and Naver fchart",
            "description": (
                "Yahoo 수정 OHLCV를 사용하고 잘못되거나 누락된 행을 "
                "Naver 조정가격 관례에 맞춰 정규화해 보완했다."
            ),
            "executed_at": generated_at,
            "tables_used": [summary["data"]["cache_path"]],
            "filters": [
                (
                    f"관측기간 {summary['data']['observed_start']}~"
                    f"{summary['data']['observed_end']}"
                ),
                "30개 KOSPI 종목 + KODEX 200",
            ],
        },
    }
    sources = [
        scorecard_source,
        headline_source,
        equity_five_source,
        equity_one_source,
        code_source,
        market_source,
    ]

    manifest = {
        "version": 1,
        "surface": "report",
        "title": title,
        "description": (
            "기존 실시간 TurtleTrader를 일봉 이벤트로 재구성한 "
            "최근 5년·1년 성과 검증 보고서"
        ),
        "generatedAt": generated_at,
        "cards": [
            {
                "id": "fixed_5y_return",
                "description": "보유종목 감시 누락만 고친 30종목판의 5년 fresh-start",
                "dataset": "headline",
                "sourceId": "legacy_headline",
                "metrics": [
                    {
                        "label": "5년 총수익",
                        "field": "fixed_5y_return",
                        "format": "percent",
                        "signed": True,
                    },
                    {
                        "label": "KODEX 대비",
                        "field": "fixed_5y_excess",
                        "format": "percent",
                        "signed": True,
                    },
                ],
            },
            {
                "id": "fixed_1y_return",
                "description": "보유종목 감시 누락만 고친 30종목판의 1년 fresh-start",
                "dataset": "headline",
                "sourceId": "legacy_headline",
                "metrics": [
                    {
                        "label": "1년 총수익",
                        "field": "fixed_1y_return",
                        "format": "percent",
                        "signed": True,
                    },
                    {
                        "label": "KODEX 대비",
                        "field": "fixed_1y_excess",
                        "format": "percent",
                        "signed": True,
                    },
                    {
                        "label": "carry-state",
                        "field": "fixed_1y_carry_return",
                        "format": "percent",
                        "signed": True,
                    },
                ],
            },
            {
                "id": "fixed_5y_risk",
                "description": "5년 손실 위험과 평균 투자 비중",
                "dataset": "headline",
                "sourceId": "legacy_headline",
                "metrics": [
                    {
                        "label": "5년 최대낙폭",
                        "field": "fixed_5y_drawdown",
                        "format": "percent",
                        "signed": True,
                    },
                    {
                        "label": "평균 총노출",
                        "field": "fixed_5y_exposure",
                        "format": "percent",
                    },
                ],
            },
            {
                "id": "literal_bug",
                "description": "원본 코드가 보유종목 감시를 건너뛴 누적 포지션·일",
                "dataset": "headline",
                "sourceId": "legacy_headline",
                "metrics": [
                    {
                        "label": "감시 누락",
                        "field": "literal_ignored_position_days",
                        "format": "number",
                    },
                    {
                        "label": "5년 총수익",
                        "field": "literal_5y_return",
                        "format": "percent",
                        "signed": True,
                    },
                ],
            },
        ],
        "charts": [
            {
                "id": "equity_five_year",
                "title": "5년 자산지수",
                "subtitle": (
                    "의도 규칙 30종목은 "
                    f"100→{fixed_five['final_equity_krw'] / 100_000:.0f}, "
                    "KODEX 200은 "
                    f"100→{benchmark_five['final_equity_krw'] / 100_000:.0f}로 "
                    "종료했다."
                ),
                "type": "line",
                "dataset": "equity_5y_monthly",
                "sourceId": "legacy_equity_5y",
                "valueFormat": "number",
                "encodings": {
                    "x": {
                        "field": "date",
                        "type": "temporal",
                        "label": "날짜",
                    },
                    "y": {
                        "field": "equity_index",
                        "type": "quantitative",
                        "label": "자산지수 (시작=100)",
                    },
                    "color": {
                        "field": "strategy_label",
                        "type": "nominal",
                        "label": "전략",
                    },
                    "tooltip": [
                        {
                            "field": "drawdown",
                            "type": "quantitative",
                            "label": "낙폭",
                            "format": "percent",
                        },
                        {
                            "field": "gross_exposure",
                            "type": "quantitative",
                            "label": "총노출",
                            "format": "percent",
                        },
                        {
                            "field": "position_count",
                            "type": "quantitative",
                            "label": "보유종목 수",
                        },
                    ],
                },
                "yAxisTitle": "자산지수 (시작=100)",
                "layout": "full",
            },
            {
                "id": "equity_one_year",
                "title": "최근 1년 자산지수",
                "subtitle": (
                    "의도 규칙 30종목은 "
                    f"{fixed_one['total_return']:.2%} 수익이었지만 "
                    "같은 기간 시장 상승을 크게 밑돌았다."
                ),
                "type": "line",
                "dataset": "equity_1y_daily",
                "sourceId": "legacy_equity_1y",
                "valueFormat": "number",
                "encodings": {
                    "x": {
                        "field": "date",
                        "type": "temporal",
                        "label": "날짜",
                    },
                    "y": {
                        "field": "equity_index",
                        "type": "quantitative",
                        "label": "자산지수 (시작=100)",
                    },
                    "color": {
                        "field": "strategy_label",
                        "type": "nominal",
                        "label": "전략",
                    },
                    "tooltip": [
                        {
                            "field": "drawdown",
                            "type": "quantitative",
                            "label": "낙폭",
                            "format": "percent",
                        },
                        {
                            "field": "cash_ratio",
                            "type": "quantitative",
                            "label": "현금비중",
                            "format": "percent",
                        },
                        {
                            "field": "position_count",
                            "type": "quantitative",
                            "label": "보유종목 수",
                        },
                    ],
                },
                "yAxisTitle": "자산지수 (시작=100)",
                "layout": "full",
            },
        ],
        "tables": [
            {
                "id": "scorecard_table",
                "title": "5년·1년 fresh-start 성적표",
                "subtitle": "수익률과 비용은 모두 기말 강제청산 전 순자산 기준이다.",
                "dataset": "fresh_scorecard",
                "sourceId": "legacy_scorecard",
                "defaultSort": {
                    "field": "total_return",
                    "direction": "desc",
                },
                "columns": [
                    {"field": "window_label", "label": "기간", "type": "text"},
                    {
                        "field": "strategy_label",
                        "label": "전략",
                        "type": "text",
                    },
                    {
                        "field": "total_return",
                        "label": "총수익",
                        "format": "percent",
                    },
                    {"field": "cagr", "label": "CAGR", "format": "percent"},
                    {"field": "sharpe", "label": "Sharpe", "format": "number"},
                    {
                        "field": "max_drawdown",
                        "label": "최대낙폭",
                        "format": "percent",
                    },
                    {
                        "field": "average_gross_exposure",
                        "label": "평균 총노출",
                        "format": "percent",
                    },
                    {
                        "field": "closed_trades",
                        "label": "완료 거래",
                        "format": "number",
                    },
                    {
                        "field": "closed_trade_win_rate",
                        "label": "승률",
                        "format": "percent",
                    },
                    {
                        "field": "entry_cash_cap_breaches",
                        "label": "10% 초과 진입",
                        "format": "number",
                    },
                    {
                        "field": "max_entry_cash_fraction",
                        "label": "최대 진입비중",
                        "format": "percent",
                    },
                    {
                        "field": "total_cost_krw",
                        "label": "비용 (KRW)",
                        "format": "number",
                    },
                    {
                        "field": "ignored_position_days",
                        "label": "감시 누락",
                        "format": "number",
                    },
                ],
            }
        ],
        "sources": [
            {
                "id": source["id"],
                "label": source["label"],
                **(
                    {"path": source["path"]}
                    if "path" in source
                    else {"href": source["href"]}
                ),
            }
            for source in sources
        ],
        "blocks": [
            {"id": "title", "type": "markdown", "body": f"# {title}"},
            {
                "id": "executive_summary",
                "type": "markdown",
                "sourceId": "legacy_scorecard",
                "body": (
                    "## Executive Summary\n\n"
                    "- **주 결과:** 보유종목 감시 누락만 고친 30종목판은 "
                    f"최근 5년 **{fixed_five['total_return']:+.2%}**, Sharpe "
                    f"**{fixed_five['sharpe']:.2f}**, 최대낙폭 "
                    f"**{fixed_five['max_drawdown']:.2%}**였다.\n"
                    "- 최근 1년 fresh-start는 "
                    f"**{fixed_one['total_return']:+.2%}**였지만 KODEX 200 "
                    f"**{benchmark_one['total_return']:+.2%}**를 크게 밑돌았다.\n"
                    "- 원본 코드 그대로의 5년 "
                    f"**{literal_five['total_return']:+.2%}**는 "
                    f"**{int(literal_five['ignored_position_days']):,} "
                    "position-days**의 청산 감시 누락을 포함하므로 "
                    "유효한 전략 성과가 아니다.\n"
                    "- 결론은 **실전 승격 보류**다. 분봉과 point-in-time "
                    "유니버스로 재검증하기 전에는 자동매매 근거가 부족하다."
                ),
            },
            {
                "id": "headline_metrics",
                "type": "metric-strip",
                "cardIds": [
                    "fixed_5y_return",
                    "fixed_1y_return",
                    "fixed_5y_risk",
                    "literal_bug",
                ],
            },
            {
                "id": "method",
                "type": "markdown",
                "sourceId": "legacy_strategy_code",
                "body": (
                    "## 재구성한 실제 규칙\n\n"
                    "- 직전 20거래일 고가 돌파 매수, 직전 20거래일 저가 "
                    "또는 상향-only `2 × ATR14` stop 청산\n"
                    "- ATR14는 직전 13개 완료 TR과 결정론적 장중 경로의 "
                    "현재 부분봉 TR로 계산\n"
                    "- 가용현금 1% 위험예산, 종목당 가용현금 10% 목표상한, "
                    "정수주, 최대 4종목\n"
                    "- 원본의 최소 1주 규칙이 목표상한보다 우선해 고가주는 "
                    "10%를 초과할 수 있음\n"
                    "- 장전 동적 순위의 앞 4종목만 신규 진입 대상으로 사용\n"
                    "- 선언만 된 55일 System 2와 피라미딩은 실제 경로에서 제외\n"
                    "- `legacy_fixed_30`은 신규 후보만 교체하고 보유종목은 "
                    "청산까지 계속 감시한다."
                ),
            },
            {
                "id": "five_year_heading",
                "type": "markdown",
                "body": (
                    "## 최근 5년 결과\n\n"
                    "5년 fresh-start는 2021-07-16에 현금 "
                    "₩10,000,000으로 시작했다."
                ),
            },
            {
                "id": "five_year_chart",
                "type": "chart",
                "chartId": "equity_five_year",
                "layout": "full",
            },
            {
                "id": "five_year_interpretation",
                "type": "markdown",
                "sourceId": "legacy_scorecard",
                "body": (
                    "## 5년 해석\n\n"
                    "`legacy_fixed_30`은 평균 총노출이 "
                    f"**{fixed_five['average_gross_exposure']:.2%}**였고 "
                    f"완료 거래가 **{int(fixed_five['closed_trades']):,}회**, "
                    f"비용이 **₩{fixed_five['total_cost_krw']:,.0f}**이었다. "
                    "최소 1주 규칙 때문에 10% 목표상한을 "
                    f"**{int(fixed_five['entry_cash_cap_breaches']):,}회** "
                    "넘었고 최대 진입비중은 "
                    f"**{fixed_five['max_entry_cash_fraction']:.2%}**였다. "
                    "강한 시장 상승의 대부분을 현금으로 보냈고 잦은 "
                    "재진입 비용까지 겹쳐 KODEX 200보다 "
                    f"**{abs(fixed_five['excess_total_return_vs_benchmark']):.2%}p** "
                    "뒤졌다. 8종목 민감도 "
                    f"**{fixed_eight_five['total_return']:+.2%}**는 유니버스 "
                    "선택에 성과가 "
                    "크게 흔들린다는 증거이지, 8종목이 확정 우위라는 뜻은 아니다."
                ),
            },
            {
                "id": "one_year_heading",
                "type": "markdown",
                "body": (
                    "## 최근 1년 결과\n\n"
                    "fresh-start는 2025-07-16에 모든 전략을 현금에서 "
                    "다시 시작한 비교다."
                ),
            },
            {
                "id": "one_year_chart",
                "type": "chart",
                "chartId": "equity_one_year",
                "layout": "full",
            },
            {
                "id": "one_year_interpretation",
                "type": "markdown",
                "sourceId": "legacy_scorecard",
                "body": (
                    "## 1년 해석\n\n"
                    "`legacy_fixed_30` fresh-start는 "
                    f"**{fixed_one['total_return']:+.2%}**, Sharpe "
                    f"**{fixed_one['sharpe']:.2f}**, 최대낙폭 "
                    f"**{fixed_one['max_drawdown']:.2%}**였다. 5년 연속 상태를 "
                    "이어받은 마지막 1년은 "
                    f"**{fixed_carry['total_return']:+.2%}**로, 시작 상태가 "
                    "결과에 영향을 줬다. 원본 버그 보존판은 이 기간 "
                    f"**{literal_one['total_return']:+.2%}**였고 "
                    f"**{int(literal_one['ignored_position_days']):,} "
                    "position-days**를 감시하지 않았다."
                ),
            },
            {
                "id": "scorecard_heading",
                "type": "markdown",
                "body": (
                    "## 상세 성적표\n\n"
                    "원본 버그 보존판은 참고용 구현 감사 결과로만 읽어야 한다."
                ),
            },
            {
                "id": "scorecard",
                "type": "table",
                "tableId": "scorecard_table",
                "layout": "full",
            },
            {
                "id": "next_steps",
                "type": "markdown",
                "body": (
                    "## 권고 조치\n\n"
                    "1. 현재 전략은 **research-only**로 유지한다.\n"
                    "2. KRX point-in-time 종목 master, 상장폐지·거래정지·기업행사 "
                    "이력을 포함해 생존편향을 제거한다.\n"
                    "3. 분봉 또는 틱 데이터로 돌파·stop·VI·부분체결 순서를 "
                    "재현한다.\n"
                    "4. 규칙과 비용을 동결한 뒤 최소 60거래일 shadow/paper "
                    "원장을 새 미관측 표본으로 수집한다.\n"
                    "5. 8종목 결과를 채택하려면 사후선택이 아닌 사전 고정 "
                    "유니버스 기준을 먼저 정한다."
                ),
            },
            {
                "id": "further_questions",
                "type": "markdown",
                "body": (
                    "## 추가로 답해야 할 질문\n\n"
                    "- 실제 과거 `.env`의 유니버스와 파라미터를 복구할 수 있는가?\n"
                    "- 원본이 비용을 무시했으므로 계좌별 실제 수수료·체결 "
                    "슬리피지를 어떤 값으로 고정할 것인가?\n"
                    "- 시장 강세 때 낮은 노출을 보완할 벤치마크 레짐 또는 "
                    "현금 운용 규칙을 허용할 것인가?\n"
                    "- 20일 재진입의 높은 회전율을 줄일 cooldown이나 "
                    "last-loser filter를 사전에 명세할 것인가?"
                ),
            },
            {
                "id": "caveats",
                "type": "markdown",
                "sourceId": "market_data",
                "body": (
                    "## 데이터·모형 한계\n\n"
                    "- 품질 상태는 `share_with_caveats`: Naver 보완 "
                    f"{summary['data']['repaired_from_naver_rows']:,}행과 "
                    "소스 공통 누락 "
                    f"{len(summary['data']['excluded_source_wide_sessions'])}"
                    "거래일을 기록했다.\n"
                    "- 현재 생존 30종목 고정 표본이라 상장폐지·과거 편출 종목이 "
                    "빠지는 생존편향이 있다.\n"
                    "- 수정 일봉을 총수익 가격 근사로 사용했다. 원본의 1분 "
                    "순서, 호가, 부분체결, VI는 재현하지 못한다.\n"
                    "- 기말 보유분은 종가 평가하고 강제매도 비용은 차감하지 않았다.\n"
                    "- 이 역사 구간은 이미 확인됐으므로 향후 수익을 보장하거나 "
                    "새 미관측 검증을 대신하지 않는다."
                ),
            },
        ],
    }
    snapshot = {
        "version": 1,
        "generatedAt": generated_at,
        "status": "ready",
        "datasets": {
            "headline": _records(headline),
            "fresh_scorecard": _records(fresh_scorecard),
            "equity_5y_monthly": _records(equity_five),
            "equity_1y_daily": _records(equity_one),
        },
    }
    payload = {
        "surface": "report",
        "manifest": manifest,
        "snapshot": snapshot,
        "sources": sources,
        "package_info": {
            "root": "artifacts/legacy_turtle",
            "manifestPath": "artifact.json",
            "snapshotPath": "artifact.json",
            "controls": {
                "edit": False,
                "refresh": False,
                "persistence": False,
            },
        },
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
