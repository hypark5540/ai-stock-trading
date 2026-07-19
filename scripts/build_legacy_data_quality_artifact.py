from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "artifacts/legacy_turtle"
STRICT = ROOT / "artifacts/legacy_turtle_strict"
OUTPUT = STRICT / "data_quality_artifact.json"


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    clean = frame.replace({np.nan: None, np.inf: None, -np.inf: None})
    return clean.to_dict(orient="records")


def _row(
    frame: pd.DataFrame,
    window: str,
    strategy: str,
) -> pd.Series:
    matches = frame.loc[
        frame["window"].eq(window) & frame["strategy"].eq(strategy)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {window}/{strategy}")
    return matches.iloc[0]


def _source(
    *,
    source_id: str,
    label: str,
    path: str | None = None,
    href: str | None = None,
    engine: str,
    description: str,
    executed_at: str,
    sql: str | None = None,
    tables_used: list[str] | None = None,
    filters: list[str] | None = None,
    metric_definitions: list[str] | None = None,
) -> dict[str, object]:
    query: dict[str, object] = {
        "engine": engine,
        "description": description,
        "executed_at": executed_at,
    }
    if sql is not None:
        query["language"] = "sql"
        query["sql"] = sql
    if tables_used:
        query["tables_used"] = tables_used
    if filters:
        query["filters"] = filters
    if metric_definitions:
        query["metric_definitions"] = metric_definitions

    result: dict[str, object] = {
        "id": source_id,
        "label": label,
        "query": query,
    }
    if path is not None:
        result["path"] = path
    if href is not None:
        result["href"] = href
    return result


def main() -> None:
    old_scorecard = pd.read_csv(OLD / "scorecard.csv")
    strict_scorecard = pd.read_csv(STRICT / "scorecard.csv")
    summary = json.loads(
        (STRICT / "summary.json").read_text(encoding="utf-8")
    )
    quality = json.loads(
        (STRICT / "data_quality.json").read_text(encoding="utf-8")
    )
    provider_metadata = json.loads(
        (ROOT / summary["data"]["metadata_path"]).read_text(
            encoding="utf-8"
        )
    )
    audit_path = ROOT / summary["data"]["source_audit_path"]
    audit = pd.read_parquet(audit_path)

    old_five = _row(old_scorecard, "5y_fresh", "legacy_fixed_30")
    old_one = _row(old_scorecard, "1y_fresh", "legacy_fixed_30")
    strict_five = _row(strict_scorecard, "5y_fresh", "legacy_fixed_30")
    strict_one = _row(strict_scorecard, "1y_fresh", "legacy_fixed_30")
    strict_carry = _row(strict_scorecard, "1y_carry", "legacy_fixed_30")
    raw_five = _row(
        strict_scorecard,
        "5y_fresh_kis_raw",
        "legacy_fixed_30_kis_raw",
    )
    raw_one = _row(
        strict_scorecard,
        "1y_fresh_kis_raw",
        "legacy_fixed_30_kis_raw",
    )
    benchmark_five = _row(
        strict_scorecard,
        "5y_fresh",
        "benchmark_kodex200",
    )
    benchmark_one = _row(
        strict_scorecard,
        "1y_fresh",
        "benchmark_kodex200",
    )

    audit_stats = summary["data"]["source_audit"]
    audit_rows = int(audit_stats["audit_row_count"])
    q_rows = int(audit_stats["quarantined_rows"])
    q_share = q_rows / audit_rows
    volume_repair_rows = int(
        audit_stats["selected_source_counts"].get(
            "hybrid_yahoo_price_naver_volume",
            0,
        )
    )
    five_delta = strict_five["total_return"] - old_five["total_return"]
    one_delta = strict_one["total_return"] - old_one["total_return"]

    performance_summary = pd.DataFrame(
        [
            {
                "strict_5y_return": strict_five["total_return"],
                "old_5y_return": old_five["total_return"],
                "delta_5y": five_delta,
                "strict_1y_return": strict_one["total_return"],
                "old_1y_return": old_one["total_return"],
                "delta_1y": one_delta,
                "strict_5y_mdd": strict_five["max_drawdown"],
                "strict_5y_sharpe": strict_five["sharpe"],
                "strict_1y_mdd": strict_one["max_drawdown"],
                "strict_1y_sharpe": strict_one["sharpe"],
                "strict_1y_carry_return": strict_carry["total_return"],
                "benchmark_5y_return": benchmark_five["total_return"],
                "benchmark_1y_return": benchmark_one["total_return"],
                "five_year_excess": strict_five[
                    "excess_total_return_vs_benchmark"
                ],
                "one_year_excess": strict_one[
                    "excess_total_return_vs_benchmark"
                ],
                "raw_5y_return": raw_five["total_return"],
                "raw_1y_return": raw_one["total_return"],
            }
        ]
    )

    audit_summary = pd.DataFrame(
        [
            {
                "audit_rows": audit_rows,
                "strict_rows": int(audit_stats["strict_row_count"]),
                "quarantined_rows": q_rows,
                "quarantined_share": q_share,
                "yahoo_zero_flat_rows": int(
                    audit_stats["yahoo_zero_flat_rows"]
                ),
                "price_disagreement_rows": int(
                    audit_stats["price_disagreement_rows"]
                ),
                "causal_naver_price_repairs": int(
                    audit_stats["causal_naver_repair_rows"]
                ),
                "naver_volume_repairs": volume_repair_rows,
                "ratio_regime_changes": int(
                    audit_stats["causal_ratio_regime_change_rows"]
                ),
                "quality_status": summary["data"]["quality_status"],
                "analysis_disposition": summary["data"][
                    "analysis_disposition"
                ],
                "raw_snapshot_count": len(
                    provider_metadata["raw_snapshots"]
                ),
                "digested_transformed_artifact_count": len(
                    provider_metadata["artifacts"]
                ),
            }
        ]
    )

    grade_counts = (
        audit["audit_grade"]
        .value_counts()
        .reindex(["A", "B", "Q"], fill_value=0)
        .rename_axis("audit_grade")
        .reset_index(name="rows")
    )
    grade_labels = {
        "A": "A · 교차검증 일치",
        "B": "B · 보완/단일소스",
        "Q": "Q · 격리",
    }
    grade_counts["grade_label"] = grade_counts["audit_grade"].map(
        grade_labels
    )
    grade_counts["share"] = grade_counts["rows"] / audit_rows
    grade_counts["grade_order"] = grade_counts["audit_grade"].map(
        {"A": 1, "B": 2, "Q": 3}
    )

    performance_comparison = pd.DataFrame(
        [
            {
                "window": "5y_fresh",
                "window_label": "최근 5년",
                "period_order": 1,
                "dataset": "before",
                "dataset_label": "정제 전 잠정치",
                "dataset_order": 1,
                "total_return": old_five["total_return"],
                "sharpe": old_five["sharpe"],
                "max_drawdown": old_five["max_drawdown"],
            },
            {
                "window": "5y_fresh",
                "window_label": "최근 5년",
                "period_order": 1,
                "dataset": "strict",
                "dataset_label": "교차검증 strict",
                "dataset_order": 2,
                "total_return": strict_five["total_return"],
                "sharpe": strict_five["sharpe"],
                "max_drawdown": strict_five["max_drawdown"],
            },
            {
                "window": "1y_fresh",
                "window_label": "최근 1년",
                "period_order": 2,
                "dataset": "before",
                "dataset_label": "정제 전 잠정치",
                "dataset_order": 1,
                "total_return": old_one["total_return"],
                "sharpe": old_one["sharpe"],
                "max_drawdown": old_one["max_drawdown"],
            },
            {
                "window": "1y_fresh",
                "window_label": "최근 1년",
                "period_order": 2,
                "dataset": "strict",
                "dataset_label": "교차검증 strict",
                "dataset_order": 2,
                "total_return": strict_one["total_return"],
                "sharpe": strict_one["sharpe"],
                "max_drawdown": strict_one["max_drawdown"],
            },
        ]
    )

    monthly_base = audit.assign(
        month=pd.to_datetime(audit["date"])
        .dt.to_period("M")
        .dt.to_timestamp(),
        price_repair=audit["selected_source"].eq("naver"),
        volume_repair=audit["selected_source"].eq(
            "hybrid_yahoo_price_naver_volume"
        ),
    )
    monthly_wide = (
        monthly_base.groupby("month", as_index=False)
        .agg(
            quarantined=("quarantined", "sum"),
            price_repair=("price_repair", "sum"),
            volume_repair=("volume_repair", "sum"),
        )
        .sort_values("month")
    )
    monthly_interventions = monthly_wide.melt(
        id_vars="month",
        var_name="intervention",
        value_name="rows",
    )
    intervention_labels = {
        "quarantined": "Q 격리",
        "price_repair": "Naver 가격 보완",
        "volume_repair": "Naver 거래량 보완",
    }
    monthly_interventions["intervention_label"] = monthly_interventions[
        "intervention"
    ].map(intervention_labels)
    monthly_interventions["month"] = monthly_interventions[
        "month"
    ].dt.strftime("%Y-%m-%d")
    monthly_interventions = monthly_interventions.sort_values(
        ["month", "intervention"]
    )

    table_pairs = [
        (
            1,
            "최근 5년",
            "legacy_fixed_30",
            "의도 규칙 30종목",
            "수정 OHLC · 주 결과",
            "5y_fresh",
        ),
        (
            2,
            "최근 5년",
            "legacy_fixed_30_kis_raw",
            "의도 규칙 30종목",
            "원주가 · 민감도",
            "5y_fresh_kis_raw",
        ),
        (
            3,
            "최근 5년",
            "benchmark_kodex200",
            "KODEX 200",
            "수정 OHLC · 주 결과",
            "5y_fresh",
        ),
        (
            4,
            "최근 5년",
            "benchmark_kodex200",
            "KODEX 200",
            "원주가 · 민감도",
            "5y_fresh_kis_raw",
        ),
        (
            5,
            "최근 1년",
            "legacy_fixed_30",
            "의도 규칙 30종목",
            "수정 OHLC · 주 결과",
            "1y_fresh",
        ),
        (
            6,
            "최근 1년",
            "legacy_fixed_30_kis_raw",
            "의도 규칙 30종목",
            "원주가 · 민감도",
            "1y_fresh_kis_raw",
        ),
        (
            7,
            "최근 1년",
            "benchmark_kodex200",
            "KODEX 200",
            "수정 OHLC · 주 결과",
            "1y_fresh",
        ),
        (
            8,
            "최근 1년",
            "benchmark_kodex200",
            "KODEX 200",
            "원주가 · 민감도",
            "1y_fresh_kis_raw",
        ),
    ]
    table_rows: list[dict[str, object]] = []
    for (
        sort_order,
        window_label,
        strategy,
        strategy_label,
        price_basis_label,
        window,
    ) in table_pairs:
        result = _row(strict_scorecard, window, strategy)
        table_rows.append(
            {
                "sort_order": sort_order,
                "scenario_label": (
                    f"{sort_order} · {window_label} / {price_basis_label}"
                ),
                "window_label": window_label,
                "strategy_label": strategy_label,
                "price_basis_label": price_basis_label,
                "total_return": result["total_return"],
                "cagr": result["cagr"],
                "sharpe": result["sharpe"],
                "max_drawdown": result["max_drawdown"],
                "average_gross_exposure": result[
                    "average_gross_exposure"
                ],
                "closed_trades": int(result["closed_trades"]),
                "closed_trade_win_rate": result["closed_trade_win_rate"],
                "total_cost_krw": round(float(result["total_cost_krw"])),
            }
        )
    sensitivity_scorecard = pd.DataFrame(table_rows)

    helper_frames = {
        "artifact_performance_summary.csv": performance_summary,
        "artifact_audit_summary.csv": audit_summary,
        "artifact_audit_grade_counts.csv": grade_counts,
        "artifact_performance_comparison.csv": performance_comparison,
        "artifact_monthly_interventions.csv": monthly_interventions,
        "artifact_sensitivity_scorecard.csv": sensitivity_scorecard,
    }
    STRICT.mkdir(parents=True, exist_ok=True)
    for filename, frame in helper_frames.items():
        frame.to_csv(STRICT / filename, index=False)

    generated_at = datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
    score_metrics = [
        "총수익 = 기말 순자산 / KRW 10,000,000 - 1",
        "CAGR = (기말 순자산 / 기초 순자산)^(365.25/경과일수) - 1",
        "Sharpe = 무위험수익률 0, 일수익 평균/표준편차를 252일로 연율화",
        "최대낙폭 = 기초자금 앵커 포함 직전 순자산 고점 대비 최저 하락률",
        "비용 = 수수료 1.5bp + 슬리피지 5bp/side + 유효일자별 매도세",
    ]
    sources = [
        _source(
            source_id="performance_summary",
            label="Strict 성과 핵심 지표",
            path=(
                "artifacts/legacy_turtle_strict/"
                "artifact_performance_summary.csv"
            ),
            engine="duckdb",
            description=(
                "정제 전 잠정 scorecard와 교차검증 strict scorecard에서 "
                "대표 5년·1년 성과와 차이를 추출했다."
            ),
            executed_at=generated_at,
            sql=(
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle_strict/"
                "artifact_performance_summary.csv', header = true)"
            ),
            tables_used=[
                (
                    "artifacts/legacy_turtle_strict/"
                    "artifact_performance_summary.csv"
                ),
                "artifacts/legacy_turtle_strict/scorecard.csv",
                "artifacts/legacy_turtle/scorecard.csv",
            ],
            filters=[
                "대표 전략 = legacy_fixed_30",
                "5년 fresh-start = 2021-07-16~2026-07-16",
                "1년 fresh-start = 2025-07-16~2026-07-16",
                "시작자금 = KRW 10,000,000",
            ],
            metric_definitions=score_metrics,
        ),
        _source(
            source_id="performance_comparison",
            label="정제 전·후 대표 전략 비교",
            path=(
                "artifacts/legacy_turtle_strict/"
                "artifact_performance_comparison.csv"
            ),
            engine="duckdb",
            description=(
                "동일한 대표 전략의 정제 전 잠정치와 strict 재실행 결과를 "
                "5년·1년별 long-form으로 정리했다."
            ),
            executed_at=generated_at,
            sql=(
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle_strict/"
                "artifact_performance_comparison.csv', header = true) "
                "ORDER BY period_order, dataset_order"
            ),
            tables_used=[
                (
                    "artifacts/legacy_turtle_strict/"
                    "artifact_performance_comparison.csv"
                ),
                "artifacts/legacy_turtle_strict/scorecard.csv",
                "artifacts/legacy_turtle/scorecard.csv",
            ],
            filters=[
                "전략 = legacy_fixed_30",
                "기간 = 5y_fresh 또는 1y_fresh",
            ],
            metric_definitions=score_metrics,
        ),
        _source(
            source_id="audit_summary",
            label="Yahoo–Naver 전수 교차검증 요약",
            path=(
                "artifacts/legacy_turtle_strict/"
                "artifact_audit_summary.csv"
            ),
            engine="duckdb",
            description=(
                "모든 날짜×종목 행의 소스 감사 결과를 합계하고 strict "
                "포함·격리·가격·거래량 보완 건수를 집계했다."
            ),
            executed_at=generated_at,
            sql=(
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle_strict/"
                "artifact_audit_summary.csv', header = true)"
            ),
            tables_used=[
                (
                    "artifacts/legacy_turtle_strict/"
                    "artifact_audit_summary.csv"
                ),
                summary["data"]["source_audit_path"],
                summary["data"]["metadata_path"],
            ],
            filters=[
                "관측기간 = 2021-02-19~2026-07-16",
                "유니버스 = 30개 KOSPI 종목 + KODEX 200",
                "strict 입력 = audit_grade IN ('A', 'B')",
                "격리 = audit_grade = 'Q'",
            ],
            metric_definitions=[
                "감사 행 = 거래일×종목 조합",
                "격리율 = Q행 / 전체 감사 행",
                "가격 보완 = causal 정규화 후 Naver OHLC를 선택한 행",
                "거래량 보완 = Yahoo 가격과 Naver 거래량을 결합한 행",
                "원본 snapshot = 종목별 Yahoo JSON 또는 Naver XML 응답",
            ],
        ),
        _source(
            source_id="audit_grade_counts",
            label="소스 감사 등급별 행 수",
            path=(
                "artifacts/legacy_turtle_strict/"
                "artifact_audit_grade_counts.csv"
            ),
            engine="duckdb",
            description="A/B/Q 등급별 날짜×종목 행 수와 비중이다.",
            executed_at=generated_at,
            sql=(
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle_strict/"
                "artifact_audit_grade_counts.csv', header = true) "
                "ORDER BY grade_order"
            ),
            tables_used=[
                (
                    "artifacts/legacy_turtle_strict/"
                    "artifact_audit_grade_counts.csv"
                ),
                summary["data"]["source_audit_path"],
            ],
            filters=[
                "관측기간 = 2021-02-19~2026-07-16",
                "유니버스 = 30개 KOSPI 종목 + KODEX 200",
            ],
            metric_definitions=[
                "A = 과거 중첩값으로 정규화한 두 정상 소스 가격이 허용범위 내 일치",
                "B = 정상 단일소스, 정규화 warm-up, causal 가격 보완 또는 거래량 보완",
                "Q = 정상 가격 간 중대 불일치, 판단 근거 부족 또는 비거래 placeholder",
            ],
        ),
        _source(
            source_id="monthly_interventions",
            label="월별 소스 감사 개입",
            path=(
                "artifacts/legacy_turtle_strict/"
                "artifact_monthly_interventions.csv"
            ),
            engine="duckdb",
            description=(
                "Q 격리, causal Naver 가격 보완, Naver 거래량 보완을 "
                "월별 long-form으로 집계했다."
            ),
            executed_at=generated_at,
            sql=(
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle_strict/"
                "artifact_monthly_interventions.csv', header = true) "
                "ORDER BY month, intervention"
            ),
            tables_used=[
                (
                    "artifacts/legacy_turtle_strict/"
                    "artifact_monthly_interventions.csv"
                ),
                summary["data"]["source_audit_path"],
            ],
            filters=[
                "관측기간 = 2021-02-19~2026-07-16",
                "집계 grain = 월×개입 유형",
            ],
            metric_definitions=[
                "Q 격리 = quarantined=true 행 수",
                "Naver 가격 보완 = selected_source='naver' 행 수",
                (
                    "Naver 거래량 보완 = selected_source="
                    "'hybrid_yahoo_price_naver_volume' 행 수"
                ),
            ],
        ),
        _source(
            source_id="strict_scorecard",
            label="수정주가 주 결과와 원주가 민감도 성적표",
            path=(
                "artifacts/legacy_turtle_strict/"
                "artifact_sensitivity_scorecard.csv"
            ),
            engine="duckdb",
            description=(
                "대표 전략과 KODEX 200의 수정 OHLC 주 결과 및 원주가 "
                "가격축 민감도를 5년·1년별로 정리했다."
            ),
            executed_at=generated_at,
            sql=(
                "SELECT * FROM read_csv_auto("
                "'artifacts/legacy_turtle_strict/"
                "artifact_sensitivity_scorecard.csv', header = true) "
                "ORDER BY sort_order"
            ),
            tables_used=[
                (
                    "artifacts/legacy_turtle_strict/"
                    "artifact_sensitivity_scorecard.csv"
                ),
                "artifacts/legacy_turtle_strict/scorecard.csv",
                "artifacts/legacy_turtle_strict/daily_equity.parquet",
                "artifacts/legacy_turtle_strict/trades.parquet",
            ],
            filters=[
                "대표 전략 = legacy_fixed_30",
                "벤치마크 = KODEX 200",
                "가격축 = adjusted_total_return_proxy 또는 raw sensitivity",
            ],
            metric_definitions=score_metrics,
        ),
        _source(
            source_id="provider_code",
            label="교차소스 감사·정규화 구현",
            path="src/krx_ai_trader/data/provider.py",
            engine="python-source-audit",
            description=(
                "과거 관측값만 쓰는 Yahoo–Naver 정규화, 품질 등급, "
                "가격·거래량 선택, Q 격리 구현을 검토했다."
            ),
            executed_at=generated_at,
            filters=[
                (
                    "source audit schema version = "
                    f"{provider_metadata['cache_schema_version']}"
                ),
                "normalization reference date < audited date",
            ],
        ),
        _source(
            source_id="legacy_strategy_code",
            label="Legacy TurtleTrader 원본 코드",
            href=(
                "https://github.com/hypark5540/"
                "turtle-trading-automataion/blob/"
                "953810bd23aa85bceb43af801e369b121490762a/"
                "turtle_trader.js"
            ),
            engine="source-code-audit",
            description=(
                "실행 경로의 진입·청산·ATR·포지션 크기와 동적 "
                "워치리스트 동작을 코드에서 재구성했다."
            ),
            executed_at=generated_at,
            filters=[
                "legacy commit = 953810bd23aa85bceb43af801e369b121490762a",
                "보유종목 감시 누락만 고친 legacy_fixed_30을 주 전략으로 선택",
            ],
        ),
        _source(
            source_id="kis_price_flag",
            label="한국투자증권 공식 일별시세 예제",
            href=(
                "https://github.com/koreainvestment/"
                "open-trading-api/blob/main/examples_llm/domestic_stock/"
                "inquire_daily_itemchartprice/"
                "inquire_daily_itemchartprice.py"
            ),
            engine="official-api-documentation",
            description=(
                "공식 예제의 fid_org_adj_prc 설명으로 원본 코드가 "
                "1(원주가)을 요청했다는 가격축 해석을 확인했다."
            ),
            executed_at=generated_at,
            filters=["fid_org_adj_prc: 0=수정주가, 1=원주가"],
        ),
    ]

    title = "Legacy Turtle 데이터 보강 검증 보고서"
    manifest = {
        "version": 1,
        "surface": "report",
        "title": title,
        "description": (
            "Yahoo–Naver 전수 교차검증, causal 정규화, Q 격리와 "
            "수정주가·원주가 민감도 재실행 결과"
        ),
        "generatedAt": generated_at,
        "cards": [
            {
                "id": "strict_five_year",
                "description": (
                    "대표 의도 규칙 30종목의 strict 5년 fresh-start"
                ),
                "dataset": "performance_summary",
                "sourceId": "performance_summary",
                "metrics": [
                    {
                        "label": "Strict 5년 총수익",
                        "field": "strict_5y_return",
                        "format": "percent",
                        "signed": True,
                    },
                    {
                        "label": "정제 전 대비",
                        "field": "delta_5y",
                        "format": "percent",
                        "signed": True,
                    },
                ],
            },
            {
                "id": "strict_one_year",
                "description": (
                    "대표 의도 규칙 30종목의 strict 1년 fresh-start"
                ),
                "dataset": "performance_summary",
                "sourceId": "performance_summary",
                "metrics": [
                    {
                        "label": "Strict 1년 총수익",
                        "field": "strict_1y_return",
                        "format": "percent",
                        "signed": True,
                    },
                    {
                        "label": "정제 전 대비",
                        "field": "delta_1y",
                        "format": "percent",
                        "signed": True,
                    },
                ],
            },
            {
                "id": "strict_five_year_risk",
                "description": "대표 전략의 strict 5년 손실 위험",
                "dataset": "performance_summary",
                "sourceId": "performance_summary",
                "metrics": [
                    {
                        "label": "Strict 5년 최대낙폭",
                        "field": "strict_5y_mdd",
                        "format": "percent",
                        "signed": True,
                    },
                    {
                        "label": "Sharpe",
                        "field": "strict_5y_sharpe",
                        "format": "number",
                    },
                ],
            },
            {
                "id": "quarantined_rows",
                "description": "판단 불가 또는 중대 불일치로 제외한 감사 행",
                "dataset": "audit_summary",
                "sourceId": "audit_summary",
                "metrics": [
                    {
                        "label": "Q 격리 행",
                        "field": "quarantined_rows",
                        "format": "number",
                    },
                    {
                        "label": "전체 감사 행 대비",
                        "field": "quarantined_share",
                        "format": "percent",
                    },
                    {
                        "label": "Yahoo zero-flat 검출",
                        "field": "yahoo_zero_flat_rows",
                        "format": "number",
                    },
                ],
            },
        ],
        "charts": [
            {
                "id": "performance_before_after",
                "title": (
                    "Legacy fixed-30 total return before and after data audit"
                ),
                "subtitle": (
                    "교차검증 후 5년과 1년 모두 개선됐지만, "
                    "5년 누적수익은 여전히 음수다."
                ),
                "type": "bar",
                "dataset": "performance_comparison",
                "sourceId": "performance_comparison",
                "valueFormat": "percent",
                "settings": {
                    "orientation": "vertical",
                    "groupMode": "grouped",
                },
                "encodings": {
                    "x": {
                        "field": "window_label",
                        "type": "nominal",
                        "label": "검증 기간",
                    },
                    "y": {
                        "field": "total_return",
                        "type": "quantitative",
                        "label": "총수익",
                        "format": "percent",
                    },
                    "color": {
                        "field": "dataset_label",
                        "type": "nominal",
                        "label": "데이터 버전",
                    },
                    "tooltip": [
                        {
                            "field": "sharpe",
                            "type": "quantitative",
                            "label": "Sharpe",
                            "format": "number",
                        },
                        {
                            "field": "max_drawdown",
                            "type": "quantitative",
                            "label": "최대낙폭",
                            "format": "percent",
                        },
                    ],
                },
                "yAxisTitle": "총수익",
                "layout": "full",
            },
            {
                "id": "audit_grade_distribution",
                "title": "Source audit rows by grade",
                "subtitle": (
                    "A와 B만 strict 입력에 사용했고 Q 183행은 "
                    "종목별 결측으로 격리했다."
                ),
                "type": "bar",
                "dataset": "audit_grade_counts",
                "sourceId": "audit_grade_counts",
                "valueFormat": "number",
                "settings": {
                    "orientation": "vertical",
                    "groupMode": "single",
                },
                "encodings": {
                    "x": {
                        "field": "grade_label",
                        "type": "nominal",
                        "label": "감사 등급",
                    },
                    "y": {
                        "field": "rows",
                        "type": "quantitative",
                        "label": "날짜×종목 행",
                    },
                    "tooltip": [
                        {
                            "field": "share",
                            "type": "quantitative",
                            "label": "비중",
                            "format": "percent",
                        }
                    ],
                },
                "yAxisTitle": "날짜×종목 행",
                "layout": "full",
            },
            {
                "id": "monthly_intervention_trend",
                "title": "Monthly cross-source audit interventions",
                "subtitle": (
                    "개입은 소수의 장애 구간에 집중됐고 거래량 보완은 "
                    "가격 보완과 별도로 추적했다."
                ),
                "type": "line",
                "dataset": "monthly_interventions",
                "sourceId": "monthly_interventions",
                "valueFormat": "number",
                "encodings": {
                    "x": {
                        "field": "month",
                        "type": "temporal",
                        "label": "월",
                    },
                    "y": {
                        "field": "rows",
                        "type": "quantitative",
                        "label": "개입 행",
                    },
                    "color": {
                        "field": "intervention_label",
                        "type": "nominal",
                        "label": "개입 유형",
                    },
                },
                "yAxisTitle": "날짜×종목 행",
                "layout": "full",
            },
        ],
        "tables": [
            {
                "id": "sensitivity_scorecard_table",
                "title": "Strict 주 결과와 원주가 가격축 민감도",
                "subtitle": (
                    "원주가 행은 기업행사 수량·현금배당 원장이 없는 "
                    "가격축 민감도이며 경제적 총수익이 아니다."
                ),
                "dataset": "sensitivity_scorecard",
                "sourceId": "strict_scorecard",
                "defaultSort": {
                    "field": "scenario_label",
                    "direction": "asc",
                },
                "columns": [
                    {
                        "field": "scenario_label",
                        "label": "기간 / 가격축",
                        "type": "text",
                    },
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
                    {
                        "field": "sharpe",
                        "label": "Sharpe",
                        "format": "number",
                    },
                    {
                        "field": "max_drawdown",
                        "label": "최대낙폭",
                        "format": "percent",
                    },
                    {
                        "field": "total_cost_krw",
                        "label": "비용 (KRW)",
                        "format": "number",
                    },
                ],
            }
        ],
        "sources": sources,
        "blocks": [
            {
                "id": "title",
                "type": "markdown",
                "body": f"# {title}",
            },
            {
                "id": "technical_summary",
                "type": "markdown",
                "sourceId": "performance_summary",
                "body": (
                    "## Technical summary\n\n"
                    f"- 대표 `legacy_fixed_30`의 strict 5년 총수익은 "
                    f"**{strict_five['total_return']:.2%}**, 최근 1년은 "
                    f"**{strict_one['total_return']:.2%}**다.\n"
                    f"- 정제 전 잠정치보다 각각 **{five_delta:.2%}p**, "
                    f"**{one_delta:.2%}p** 개선됐다.\n"
                    f"- 그러나 5년 KODEX 200 **"
                    f"{benchmark_five['total_return']:.2%}** 대비 "
                    f"**{strict_five['excess_total_return_vs_benchmark']:.2%}p** "
                    "뒤져 실전 승격 근거는 아니다."
                ),
            },
            {
                "id": "data_summary",
                "type": "markdown",
                "sourceId": "audit_summary",
                "body": (
                    "## Data integrity conclusion\n\n"
                    f"- Yahoo·Naver **{audit_rows:,}행**을 전수 대사해 "
                    f"A/B **{audit_stats['strict_row_count']:,}행**만 사용하고 "
                    f"Q **{q_rows:,}행({q_share:.2%})**을 격리했다.\n"
                    f"- Yahoo zero-flat **"
                    f"{audit_stats['yahoo_zero_flat_rows']:,}행**, "
                    f"Naver 가격 보완 **"
                    f"{audit_stats['causal_naver_repair_rows']:,}행**, "
                    "Naver 거래량 보완 **"
                    f"{volume_repair_rows:,}행**을 "
                    "별도 추적했다.\n"
                    f"- 자동 품질판정은 **"
                    f"{summary['data']['quality_status']}**, 연구 결과 공유 "
                    f"판정은 **{summary['data']['analysis_disposition']}**다. "
                    f"변환 전 원본 **"
                    f"{len(provider_metadata['raw_snapshots']):,}개**와 "
                    "strict bars·audit 파일의 SHA-256도 보존했다. 공식 KRX "
                    "전수 대사 전까지 연구용으로만 사용한다."
                ),
            },
            {
                "id": "headline_metrics",
                "type": "metric-strip",
                "cardIds": [
                    "strict_five_year",
                    "strict_one_year",
                    "strict_five_year_risk",
                    "quarantined_rows",
                ],
            },
            {
                "id": "key_findings",
                "type": "markdown",
                "body": (
                    "## Key findings\n\n"
                    "데이터 오류를 고치면 대표 전략의 절대 성과는 나아지지만 "
                    "장기 시장 대비 열위라는 의사결정은 바뀌지 않는다. "
                    "따라서 보강의 의미는 전략을 살리는 데 있지 않고, 잘못된 "
                    "봉이 성과를 얼마나 왜곡했는지 경계를 정하는 데 있다."
                ),
            },
            {
                "id": "performance_chart",
                "type": "chart",
                "chartId": "performance_before_after",
                "layout": "full",
            },
            {
                "id": "performance_interpretation",
                "type": "markdown",
                "sourceId": "performance_summary",
                "body": (
                    "## Performance interpretation\n\n"
                    f"5년 Sharpe는 **{old_five['sharpe']:.2f} → "
                    f"{strict_five['sharpe']:.2f}**, 최대낙폭은 "
                    f"**{old_five['max_drawdown']:.2%} → "
                    f"{strict_five['max_drawdown']:.2%}**로 개선됐다. "
                    f"최근 1년 fresh-start는 **{strict_one['total_return']:.2%}**, "
                    f"5년 상태를 이어받은 carry-state는 **"
                    f"{strict_carry['total_return']:.2%}**로 시작 상태에 민감했다."
                ),
            },
            {
                "id": "audit_chart",
                "type": "chart",
                "chartId": "audit_grade_distribution",
                "layout": "full",
            },
            {
                "id": "scope_data_definitions",
                "type": "markdown",
                "sourceId": "audit_grade_counts",
                "body": (
                    "## Scope, data, and definitions\n\n"
                    f"관측 범위는 **{quality['observed_start'][:10]}~"
                    f"{quality['observed_end'][:10]}**, 30개 KOSPI 종목과 "
                    "KODEX 200이다. `A`는 과거 중첩 구간으로 정규화한 두 "
                    "정상 소스 가격의 일치, `B`는 정상 단일소스·warm-up·"
                    "causal 보완, `Q`는 중대 불일치나 판단 근거 부족이다. "
                    "`Q`는 0으로 채우지 않고 해당 종목의 결측으로 남겼다."
                ),
            },
            {
                "id": "monthly_chart",
                "type": "chart",
                "chartId": "monthly_intervention_trend",
                "layout": "full",
            },
            {
                "id": "methodology",
                "type": "markdown",
                "sourceId": "provider_code",
                "body": (
                    "## Methodology\n\n"
                    "Yahoo와 Naver를 날짜 합집합으로 맞춘 뒤, 각 감사일보다 "
                    "엄격히 과거인 중첩 관측만으로 수정·원주가 비율을 계산했다. "
                    "안정된 비율 변화가 반복될 때만 새 기업행사 구간으로 "
                    "확정한다. 유효한 Yahoo 가격은 유지하고 거래량 차이만 큰 "
                    "경우 Naver 거래량을 결합했다. 가격을 선택할 근거가 약하면 "
                    "Q로 격리했다. 이후 동일한 전략·비용·시작자금으로 전 구간을 "
                    "다시 실행했다. Yahoo JSON과 Naver XML은 내용주소 방식으로 "
                    "보존하고, 변환 산출물까지 SHA-256으로 연결했다."
                ),
            },
            {
                "id": "raw_sensitivity",
                "type": "markdown",
                "sourceId": "strict_scorecard",
                "body": (
                    "## Raw-price sensitivity\n\n"
                    f"원본 KIS 요청값 `fid_org_adj_prc=1`에 대응하는 원주가 "
                    f"가격축 민감도는 5년 **{raw_five['total_return']:.2%}**, "
                    f"1년 **{raw_one['total_return']:.2%}**다. 주 결과인 수정 "
                    f"OHLC는 각각 **{strict_five['total_return']:.2%}**, "
                    f"**{strict_one['total_return']:.2%}**다. 원주가 계산에는 "
                    "분할·합병에 따른 보유수량 변환과 현금배당 원장이 없으므로 "
                    "실제 계좌 총수익으로 해석하지 않는다."
                ),
            },
            {
                "id": "scorecard",
                "type": "table",
                "tableId": "sensitivity_scorecard_table",
                "layout": "full",
            },
            {
                "id": "limitations",
                "type": "markdown",
                "body": (
                    "## Limitations and robustness\n\n"
                    "- Yahoo와 Naver가 같은 오류를 공유한 행은 두 소스만으로 "
                    "탐지할 수 없다.\n"
                    "- KRX 공식 인증키가 없어 공식 일별 원시가격·기업행사를 "
                    "전수 대사하지 못했다.\n"
                    "- 현재 생존 30종목 고정 유니버스라 상장폐지와 과거 "
                    "편출종목이 빠지는 생존편향이 남는다.\n"
                    "- 일봉은 장중 돌파·stop·VI·부분체결 순서를 복원하지 "
                    "못한다.\n"
                    "- 수정 OHLC는 총수익 가격 근사이며 실제 배당 현금 원장이 "
                    "아니다."
                ),
            },
            {
                "id": "recommended_next_steps",
                "type": "markdown",
                "body": (
                    "## Recommended next steps\n\n"
                    "1. KRX Open API 인증키를 발급해 KOSPI·KOSDAQ·ETF 공식 "
                    "일별 원주가를 immutable raw cache로 수집한다.\n"
                    "2. OpenDART 기업행사와 배당 원장으로 원주가 보유수량·현금 "
                    "변화를 복원한다.\n"
                    "3. point-in-time 지수 구성·상장폐지 표본으로 생존편향을 "
                    "제거한다.\n"
                    "4. 분봉 데이터로 장중 이벤트 순서를 재실행한 뒤 최소 "
                    "60거래일 shadow ledger를 새 미관측 표본으로 수집한다.\n"
                    "5. 그 전에는 `legacy_fixed_30`을 research-only로 유지한다."
                ),
            },
            {
                "id": "further_questions",
                "type": "markdown",
                "body": (
                    "## Further questions\n\n"
                    "- 실제 과거 계좌의 종목 master·수수료·체결 로그를 복구할 "
                    "수 있는가?\n"
                    "- 당시 KIS 응답 원본이나 주문 체결 원장이 남아 있는가?\n"
                    "- 실전 후보의 평가 기준을 절대수익, KODEX 초과수익, "
                    "낙폭 중 무엇으로 고정할 것인가?\n"
                    "- 30종목 유니버스는 당시 시점 기준으로 어떻게 "
                    "재구성할 것인가?"
                ),
            },
        ],
    }
    artifact = {
        "surface": "report",
        "manifest": manifest,
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "ready",
            "datasets": {
                "performance_summary": _records(performance_summary),
                "audit_summary": _records(audit_summary),
                "audit_grade_counts": _records(grade_counts),
                "performance_comparison": _records(performance_comparison),
                "monthly_interventions": _records(monthly_interventions),
                "sensitivity_scorecard": _records(sensitivity_scorecard),
            },
        },
        "sources": sources,
        "package_info": {
            "root": "artifacts/legacy_turtle_strict",
            "manifestPath": "data_quality_artifact.json",
            "snapshotPath": "data_quality_artifact.json",
            "controls": {
                "edit": False,
                "refresh": False,
                "persistence": False,
            },
        },
    }
    OUTPUT.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
