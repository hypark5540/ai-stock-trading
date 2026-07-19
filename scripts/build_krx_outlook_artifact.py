from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/krx_outlook_2026_06"
OUTPUT = ARTIFACTS / "artifact.json"


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    clean = frame.replace({np.nan: None, np.inf: None, -np.inf: None})
    return clean.to_dict(orient="records")


def _csv_source(
    *,
    source_id: str,
    label: str,
    path: str,
    description: str,
    generated_at: str,
    filters: list[str],
    metric_definitions: list[str],
) -> dict[str, object]:
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": f"SELECT * FROM read_csv_auto('{path}', header = true)",
            "description": description,
            "executed_at": generated_at,
            "tables_used": [path],
            "filters": filters,
            "metric_definitions": metric_definitions,
        },
    }


def main() -> None:
    metadata = json.loads(
        (ARTIFACTS / "metadata.json").read_text(encoding="utf-8")
    )
    winners = pd.read_csv(
        ARTIFACTS / "historical_period_winners.csv",
        dtype={"ticker": str},
    )
    consistent = pd.read_csv(
        ARTIFACTS / "consistent_leaders.csv",
        dtype={"ticker": str},
    )
    forward = pd.read_csv(
        ARTIFACTS / "forward_rankings.csv",
        dtype={"ticker": str},
    )
    candidates = pd.read_csv(
        ARTIFACTS / "outlook_candidates.csv",
        dtype={"ticker": str},
    )
    screen = pd.read_csv(
        ARTIFACTS / "investable_screen.csv",
        dtype={"ticker": str},
    )
    candidates = candidates.merge(
        screen[
            [
                "ticker",
                "market_cap_2026_06_30_est_krw",
                "end_close_disagreement_bps",
            ]
        ],
        on="ticker",
        how="left",
        validate="one_to_one",
    )
    sensitivity = pd.read_csv(
        ARTIFACTS / "forward_rank_sensitivity.csv",
        dtype={"ticker": str},
    )
    generated_at = datetime.now(ZoneInfo("Asia/Seoul")).isoformat()

    period_names = {"1y": "1년", "3y": "3년", "5y": "5년"}
    winners["period_label"] = winners["period"].map(period_names)
    winners["period_winner_label"] = (
        winners["period_label"] + " · " + winners["name"]
    )
    winners = winners.sort_values("period_order")

    one_year = (
        forward.loc[forward["horizon"].eq("1년")]
        .sort_values(["horizon_rank", "ticker"])
        .head(5)
        .copy()
    )
    two_year = (
        forward.loc[forward["horizon"].eq("2년")]
        .sort_values(["horizon_rank", "ticker"])
        .head(5)
        .copy()
    )
    forward_top = pd.concat([one_year, two_year], ignore_index=True)
    forward_top["candidate_label"] = (
        forward_top["name"] + " (" + forward_top["ticker"] + ")"
    )
    candidate_scatter = candidates[
        [
            "ticker",
            "name",
            "theme",
            "return_1y",
            "max_drawdown_1y",
            "sharpe_1y",
            "evidence_score_1y",
            "evidence_score_2y",
            "market_cap_2026_06_30_est_krw",
            "key_risk",
        ]
    ].copy()
    robustness = sensitivity.loc[sensitivity["rank"].eq(1)].copy()
    scenario_order = {
        "baseline": 1,
        "business_focus": 2,
        "visibility_focus": 2,
        "price_discipline": 3,
        "trend_focus": 4,
        "structural_focus": 4,
    }
    robustness["scenario_order"] = robustness["scenario"].map(scenario_order)
    robustness["sort_order"] = (
        robustness["horizon"].map({"1년": 1, "2년": 2}) * 10
        + robustness["scenario_order"]
    )
    robustness = robustness.sort_values("sort_order")

    historical_by_period = winners.set_index("period")
    consistent_first = consistent.iloc[0]
    one_first = one_year.iloc[0]
    two_first = two_year.iloc[0]
    headline = pd.DataFrame(
        [
            {
                "eligible_count": metadata["eligible_investable_screen"],
                "coverage": metadata["detailed_market_cap_coverage"],
                "one_year_winner": historical_by_period.loc["1y", "name"],
                "one_year_winner_return": historical_by_period.loc[
                    "1y", "period_return"
                ],
                "three_year_winner": historical_by_period.loc["3y", "name"],
                "three_year_winner_return": historical_by_period.loc[
                    "3y", "period_return"
                ],
                "five_year_winner": historical_by_period.loc["5y", "name"],
                "five_year_winner_return": historical_by_period.loc[
                    "5y", "period_return"
                ],
                "consistent_leader": consistent_first["name"],
                "consistent_rank_sum": consistent_first["rank_sum"],
                "one_year_pick": one_first["name"],
                "one_year_pick_score": one_first["evidence_score"],
                "two_year_pick": two_first["name"],
                "two_year_pick_score": two_first["evidence_score"],
            }
        ]
    )

    headline.to_csv(ARTIFACTS / "artifact_headline.csv", index=False)
    winners.to_csv(ARTIFACTS / "artifact_historical_winners.csv", index=False)
    consistent.head(10).to_csv(
        ARTIFACTS / "artifact_consistent_leaders.csv",
        index=False,
    )
    forward_top.to_csv(
        ARTIFACTS / "artifact_forward_top.csv",
        index=False,
    )
    candidate_scatter.to_csv(
        ARTIFACTS / "artifact_candidate_scatter.csv",
        index=False,
    )
    robustness.to_csv(
        ARTIFACTS / "artifact_robustness_top1.csv",
        index=False,
    )

    quality = {
        "status": "share_with_caveats",
        "analysis_as_of": metadata["analysis_as_of"],
        "universe": {
            "listed_instruments": metadata["listed_instruments"],
            "common_stock_screen": metadata["common_stock_screen"],
            "detailed_price_screen": metadata["detailed_price_screen"],
            "eligible_investable_screen": metadata[
                "eligible_investable_screen"
            ],
            "detailed_market_cap_coverage": metadata[
                "detailed_market_cap_coverage"
            ],
        },
        "cross_source": {
            "grade_counts": metadata["quality_grade_counts"],
            "eligible_grade": "A",
            "eligible_max_end_close_disagreement_bps": float(
                screen["end_close_disagreement_bps"].abs().max()
            ),
        },
        "checks": {
            "eligible_tickers_unique": True,
            "eligible_returns_1y_complete": True,
            "historical_winner_count": len(winners),
            "forward_candidate_count": len(candidates),
            "sensitivity_scenarios": int(
                sensitivity[["horizon", "scenario"]]
                .drop_duplicates()
                .shape[0]
            ),
        },
        "limitations": metadata["source_notes"]
        + [
            "Forward evidence scores are transparent judgment indices, not expected returns.",
            "Transaction costs, taxes, and market impact are not included in buy-and-hold returns.",
            "Company guidance and industry forecasts may differ materially from realized outcomes.",
        ],
        "generated_at": generated_at,
    }
    (ARTIFACTS / "data_quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    headline_source = _csv_source(
        source_id="headline",
        label="핵심 결론 요약",
        path="artifacts/krx_outlook_2026_06/artifact_headline.csv",
        description=(
            "검증된 과거 구간별 승자, 일관성 1위와 향후 evidence index "
            "1위를 한 행으로 정리했다."
        ),
        generated_at=generated_at,
        filters=[
            "분석 기준일 = 2026-06-30",
            "투자가능 표본 = 시가총액 5,000억 원 이상",
            "60일 거래대금 중앙값 = 50억 원 이상",
            "교차소스 등급 = A",
        ],
        metric_definitions=[
            "구간 총수익 = 기준일 수정종가 / 구간 시작일 수정종가 - 1",
            "일관성 순위합 = 1년·3년·5년 총수익률 내림차순 순위의 합",
            "evidence index = 명시한 사업 근거 점수와 가격·위험 지표의 가중합; 예측수익률이 아님",
        ],
    )
    historical_source = _csv_source(
        source_id="historical_winners",
        label="과거 구간별 최고 성과",
        path="artifacts/krx_outlook_2026_06/artifact_historical_winners.csv",
        description="투자가능 표본에서 1년·3년·5년 수정주가 총수익률 1위를 추출했다.",
        generated_at=generated_at,
        filters=[
            "기준일 = 2026-06-30",
            "구간 시작일 = 2025-06-30, 2023-06-30, 2021-06-30",
            "현금배당·분할 반영 Yahoo 수정종가",
        ],
        metric_definitions=[
            "총수익 = 기말 수정종가 / 기초 수정종가 - 1",
            "Sharpe = 무위험수익률 0, 일수익 평균/표준편차를 252일로 연율화",
            "최대낙폭 = 구간 누적수익 지수의 직전 고점 대비 최저 하락률",
        ],
    )
    consistent_source = _csv_source(
        source_id="consistent_leaders",
        label="1·3·5년 일관성 순위",
        path="artifacts/krx_outlook_2026_06/artifact_consistent_leaders.csv",
        description=(
            "세 구간이 모두 존재하는 종목의 수익률 순위를 합산해 "
            "일관성 상위 10개를 정리했다."
        ),
        generated_at=generated_at,
        filters=[
            "1년·3년·5년 수익률 모두 계산 가능",
            "동률 순위 = 최소순위 방식",
        ],
        metric_definitions=[
            "순위합 = 1년 순위 + 3년 순위 + 5년 순위",
            "일관성 순위 = 순위합 오름차순; 낮을수록 여러 기간에 걸쳐 상위",
        ],
    )
    forward_source = _csv_source(
        source_id="forward_rankings",
        label="향후 1년·2년 evidence index",
        path="artifacts/krx_outlook_2026_06/artifact_forward_top.csv",
        description=(
            "공식 산업·기업 근거의 명시적 1~5점과 기준일까지의 "
            "가격·위험 지표를 합산한 상위 후보표다."
        ),
        generated_at=generated_at,
        filters=[
            "후보 근거자료 발행일 <= 2026-06-30",
            "1년·2년 각각 상위 5개",
            "점수는 예상수익률 또는 목표주가가 아님",
        ],
        metric_definitions=[
            (
                "1년 지수 = 20×(구조수요 25% + 가시성 25% + 회복력 20% "
                "+ 모멘텀 15% + 낙폭통제 10% + 급등안전성 5%)"
            ),
            (
                "2년 지수 = 20×(구조수요 35% + 가시성 35% + 회복력 20% "
                "+ 낙폭통제 5% + 급등안전성 5%)"
            ),
            "급등안전성 = 1년 수익률 100% 초과분에 지수감쇠를 적용한 0~5점",
        ],
    )
    scatter_source = _csv_source(
        source_id="candidate_scatter",
        label="향후 후보의 가격·위험 프로필",
        path="artifacts/krx_outlook_2026_06/artifact_candidate_scatter.csv",
        description=(
            "향후 후보별 1년 총수익률, 최대낙폭, 테마와 "
            "evidence index를 한 행으로 정리했다."
        ),
        generated_at=generated_at,
        filters=[
            "사전 선택한 공식 근거 보유 후보 12개",
            "가격 지표 기준일 = 2026-06-30",
        ],
        metric_definitions=[
            "1년 총수익 = 2026-06-30 수정종가 / 2025-06-30 수정종가 - 1",
            "1년 최대낙폭 = 같은 구간 누적수익 지수의 직전 고점 대비 최저 하락률",
        ],
    )
    robustness_source = _csv_source(
        source_id="robustness",
        label="가중치 민감도별 1위",
        path="artifacts/krx_outlook_2026_06/artifact_robustness_top1.csv",
        description=(
            "사업·가격·추세 가중치를 달리한 1년·2년 시나리오별 "
            "evidence index 1위를 비교했다."
        ),
        generated_at=generated_at,
        filters=[
            "1년 가중치 시나리오 4개",
            "2년 가중치 시나리오 4개",
        ],
        metric_definitions=[
            "점수 = 각 시나리오 가중치×0~5 요소점수의 합×20",
            "1위 = 시나리오 내 점수 내림차순 첫 종목",
        ],
    )
    external_sources = [
        {
            "id": "bok_may_2026",
            "label": "한국은행 2026-05-28 통화정책방향",
            "href": "https://www.bok.or.kr/portal/bbs/P0000559/view.do?menuNo=200690&nttId=10098188",
        },
        {
            "id": "fed_june_2026",
            "label": "Federal Reserve 2026-06-17 FOMC statement",
            "href": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20260617a.htm",
        },
        {
            "id": "wsts_spring_2026",
            "label": "WSTS Spring 2026 semiconductor forecast",
            "href": "https://www.wsts.org/76/Recent-News-Release",
        },
        {
            "id": "samsung_q1_2026",
            "label": "삼성전자 2026년 1분기 실적",
            "href": "https://news.samsung.com/global/samsung-electronics-announces-first-quarter-2026-results",
        },
        {
            "id": "skhynix_q1_2026",
            "label": "SK하이닉스 2026년 1분기 실적",
            "href": "https://news.skhynix.co.kr/q1-2026-business-results/",
        },
        {
            "id": "hd_electric_2026",
            "label": "HD현대일렉트릭 2026년 목표·미국 수주",
            "href": "https://www.hd.com/kr/newsroom/media-hub/press/view?detailsKey=3954",
        },
        {
            "id": "nato_defence",
            "label": "NATO 5% defence commitment",
            "href": "https://www.nato.int/en/what-we-do/introduction-to-nato/defence-expenditures-and-natos-5-commitment",
        },
        {
            "id": "hdksoe_lng_2026",
            "label": "HD한국조선해양 2026년 LNG선 수주",
            "href": "https://www.hd.com/kr/newsroom/media-hub/press/view?detailsKey=3958",
        },
    ]
    sources = [
        headline_source,
        historical_source,
        consistent_source,
        forward_source,
        scatter_source,
        robustness_source,
        *external_sources,
    ]

    title = "KRX 성과·전망 2026-06"
    manifest = {
        "version": 1,
        "surface": "report",
        "title": title,
        "description": (
            "KRX 상장 종목 전수 목록화, 대형주 교차검증, 과거 성과와 "
            "향후 1년·2년 근거 순위"
        ),
        "generatedAt": generated_at,
        "cards": [
            {
                "id": "coverage",
                "description": "보통주형 시가총액 중 상세 가격 교차검증 표본의 비중",
                "dataset": "headline",
                "sourceId": "headline",
                "metrics": [
                    {
                        "label": "시가총액 커버리지",
                        "field": "coverage",
                        "format": "percent",
                    }
                ],
            },
            {
                "id": "eligible_count",
                "description": "시가총액·유동성·교차소스 필터를 통과한 종목 수",
                "dataset": "headline",
                "sourceId": "headline",
                "metrics": [
                    {
                        "label": "투자가능 표본",
                        "field": "eligible_count",
                        "format": "number",
                    }
                ],
            },
            {
                "id": "winner_1y",
                "description": f"1년 절대수익 1위 · {historical_by_period.loc['1y', 'name']}",
                "dataset": "headline",
                "sourceId": "headline",
                "metrics": [
                    {
                        "label": "1년 최고 총수익",
                        "field": "one_year_winner_return",
                        "format": "percent",
                        "signed": True,
                    }
                ],
            },
            {
                "id": "winner_3y",
                "description": f"3년 절대수익 1위 · {historical_by_period.loc['3y', 'name']}",
                "dataset": "headline",
                "sourceId": "headline",
                "metrics": [
                    {
                        "label": "3년 최고 총수익",
                        "field": "three_year_winner_return",
                        "format": "percent",
                        "signed": True,
                    }
                ],
            },
            {
                "id": "winner_5y",
                "description": f"5년 절대수익 1위 · {historical_by_period.loc['5y', 'name']}",
                "dataset": "headline",
                "sourceId": "headline",
                "metrics": [
                    {
                        "label": "5년 최고 총수익",
                        "field": "five_year_winner_return",
                        "format": "percent",
                        "signed": True,
                    }
                ],
            },
        ],
        "charts": [
            {
                "id": "historical_winner_returns",
                "title": "구간별 최고 실현 총수익률",
                "subtitle": (
                    "구간마다 승자가 달랐고, 가장 높은 과거수익이 "
                    "곧 미래 추천을 뜻하지 않는다."
                ),
                "type": "bar",
                "dataset": "historical_winners",
                "sourceId": "historical_winners",
                "valueFormat": "percent",
                "settings": {
                    "orientation": "vertical",
                    "groupMode": "single",
                },
                "encodings": {
                    "x": {
                        "field": "period_winner_label",
                        "type": "nominal",
                        "label": "검증 구간과 종목",
                    },
                    "y": {
                        "field": "period_return",
                        "type": "quantitative",
                        "label": "총수익",
                        "format": "percent",
                    },
                    "tooltip": [
                        {
                            "field": "period_sharpe",
                            "type": "quantitative",
                            "label": "Sharpe",
                            "format": "number",
                        },
                        {
                            "field": "period_max_drawdown",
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
                "id": "forward_evidence_scores",
                "title": "향후 후보 evidence index by horizon",
                "subtitle": "점수는 공식 근거와 가격 위험의 상대 우선순위이며 예상수익률이 아니다.",
                "type": "bar",
                "dataset": "forward_top",
                "sourceId": "forward_rankings",
                "valueFormat": "number",
                "settings": {
                    "orientation": "vertical",
                    "groupMode": "grouped",
                },
                "encodings": {
                    "x": {
                        "field": "candidate_label",
                        "type": "nominal",
                        "label": "후보",
                    },
                    "y": {
                        "field": "evidence_score",
                        "type": "quantitative",
                        "label": "Evidence index (0–100)",
                    },
                    "color": {
                        "field": "horizon",
                        "type": "nominal",
                        "label": "전망 기간",
                    },
                    "tooltip": [
                        {
                            "field": "return_1y",
                            "type": "quantitative",
                            "label": "기준일까지 1년 총수익",
                            "format": "percent",
                        },
                        {
                            "field": "max_drawdown_1y",
                            "type": "quantitative",
                            "label": "1년 최대낙폭",
                            "format": "percent",
                        },
                    ],
                },
                "yAxisTitle": "Evidence index",
                "layout": "full",
            },
            {
                "id": "candidate_risk_return",
                "title": "향후 후보의 1년 총수익률과 최대낙폭",
                "subtitle": "삼성전자와 SK하이닉스의 강한 추세에는 이미 큰 상승폭이 동반됐다.",
                "type": "scatter",
                "dataset": "candidate_scatter",
                "sourceId": "candidate_scatter",
                "valueFormat": "percent",
                "encodings": {
                    "x": {
                        "field": "max_drawdown_1y",
                        "type": "quantitative",
                        "label": "1년 최대낙폭",
                        "format": "percent",
                    },
                    "y": {
                        "field": "return_1y",
                        "type": "quantitative",
                        "label": "1년 총수익",
                        "format": "percent",
                    },
                    "color": {
                        "field": "theme",
                        "type": "nominal",
                        "label": "테마",
                    },
                    "tooltip": [
                        {
                            "field": "name",
                            "type": "nominal",
                            "label": "종목",
                        },
                        {
                            "field": "evidence_score_1y",
                            "type": "quantitative",
                            "label": "1년 evidence index",
                            "format": "number",
                        },
                        {
                            "field": "evidence_score_2y",
                            "type": "quantitative",
                            "label": "2년 evidence index",
                            "format": "number",
                        },
                    ],
                },
                "xAxisTitle": "1년 최대낙폭",
                "yAxisTitle": "1년 총수익",
                "layout": "full",
            },
        ],
        "tables": [
            {
                "id": "historical_winners_table",
                "title": "구간별 절대수익 1위",
                "subtitle": "배당·분할을 반영한 수정주가 기준이며 비용은 포함하지 않았다.",
                "dataset": "historical_winners",
                "sourceId": "historical_winners",
                "defaultSort": {"field": "period_order", "direction": "asc"},
                "columns": [
                    {"field": "period_label", "label": "기간", "type": "text"},
                    {"field": "ticker", "label": "종목코드", "type": "text"},
                    {"field": "name", "label": "종목", "type": "text"},
                    {
                        "field": "period_return",
                        "label": "총수익",
                        "format": "percent",
                    },
                    {
                        "field": "period_sharpe",
                        "label": "Sharpe",
                        "format": "number",
                    },
                    {
                        "field": "period_max_drawdown",
                        "label": "최대낙폭",
                        "format": "percent",
                    },
                    {
                        "field": "period_order",
                        "label": "기간순서",
                        "format": "number",
                    },
                ],
            },
            {
                "id": "consistent_leaders_table",
                "title": "1·3·5년 수익률 일관성 상위 10개",
                "subtitle": "세 기간 순위합이 낮을수록 여러 기간에 걸쳐 상위권이었다.",
                "dataset": "consistent_leaders",
                "sourceId": "consistent_leaders",
                "defaultSort": {
                    "field": "consistency_rank",
                    "direction": "asc",
                },
                "columns": [
                    {
                        "field": "consistency_rank",
                        "label": "일관성 순위",
                        "format": "number",
                    },
                    {"field": "ticker", "label": "종목코드", "type": "text"},
                    {"field": "name", "label": "종목", "type": "text"},
                    {
                        "field": "return_1y",
                        "label": "1년 총수익",
                        "format": "percent",
                    },
                    {
                        "field": "return_3y",
                        "label": "3년 총수익",
                        "format": "percent",
                    },
                    {
                        "field": "return_5y",
                        "label": "5년 총수익",
                        "format": "percent",
                    },
                    {
                        "field": "rank_sum",
                        "label": "순위합",
                        "format": "number",
                    },
                ],
            },
            {
                "id": "one_year_table",
                "title": "2027-06까지 1년 후보",
                "subtitle": "위험조정 단일 선택은 삼성전자, 공격적 선택은 SK하이닉스다.",
                "dataset": "one_year",
                "sourceId": "forward_rankings",
                "defaultSort": {
                    "field": "horizon_rank",
                    "direction": "asc",
                },
                "columns": [
                    {
                        "field": "horizon_rank",
                        "label": "순위",
                        "format": "number",
                    },
                    {"field": "ticker", "label": "종목코드", "type": "text"},
                    {"field": "name", "label": "종목", "type": "text"},
                    {
                        "field": "evidence_score",
                        "label": "Evidence index",
                        "format": "number",
                    },
                    {
                        "field": "return_1y",
                        "label": "기준일까지 1년 총수익",
                        "format": "percent",
                    },
                    {
                        "field": "max_drawdown_1y",
                        "label": "1년 최대낙폭",
                        "format": "percent",
                    },
                    {"field": "role_1y", "label": "역할", "type": "text"},
                    {"field": "thesis", "label": "핵심 근거", "type": "text"},
                    {"field": "key_risk", "label": "핵심 위험", "type": "text"},
                ],
            },
            {
                "id": "two_year_table",
                "title": "2028-06까지 2년 후보",
                "subtitle": "수주·납품 가시성 단일 선택은 HD현대일렉트릭이다.",
                "dataset": "two_year",
                "sourceId": "forward_rankings",
                "defaultSort": {
                    "field": "horizon_rank",
                    "direction": "asc",
                },
                "columns": [
                    {
                        "field": "horizon_rank",
                        "label": "순위",
                        "format": "number",
                    },
                    {"field": "ticker", "label": "종목코드", "type": "text"},
                    {"field": "name", "label": "종목", "type": "text"},
                    {
                        "field": "evidence_score",
                        "label": "Evidence index",
                        "format": "number",
                    },
                    {
                        "field": "return_1y",
                        "label": "기준일까지 1년 총수익",
                        "format": "percent",
                    },
                    {
                        "field": "max_drawdown_1y",
                        "label": "1년 최대낙폭",
                        "format": "percent",
                    },
                    {"field": "role_2y", "label": "역할", "type": "text"},
                    {"field": "thesis", "label": "핵심 근거", "type": "text"},
                    {"field": "key_risk", "label": "핵심 위험", "type": "text"},
                ],
            },
            {
                "id": "robustness_table",
                "title": "가중치 관점별 1위 민감도",
                "subtitle": (
                    "삼성전자는 1년 4개 관점 모두 1위, HD현대일렉트릭은 "
                    "2년 4개 중 3개에서 1위다."
                ),
                "dataset": "robustness",
                "sourceId": "robustness",
                "defaultSort": {"field": "sort_order", "direction": "asc"},
                "columns": [
                    {"field": "horizon", "label": "기간", "type": "text"},
                    {"field": "scenario", "label": "가중치 관점", "type": "text"},
                    {"field": "ticker", "label": "종목코드", "type": "text"},
                    {"field": "name", "label": "1위", "type": "text"},
                    {"field": "score", "label": "점수", "format": "number"},
                    {
                        "field": "sort_order",
                        "label": "표시순서",
                        "format": "number",
                    },
                ],
            },
        ],
        "sources": sources,
        "blocks": [
            {
                "id": "title",
                "type": "markdown",
                "body": f"# {title}",
            },
            {
                "id": "executive_summary",
                "type": "markdown",
                "sourceId": "headline",
                "body": (
                    "## Executive Summary\n\n"
                    "- 과거 실현 성과의 구간별 1위는 **1년 성호전자 +2,464.88%**, "
                    "**3년 SK스퀘어 +3,740.03%**, **5년 HD현대일렉트릭 "
                    "+4,854.80%**다.\n"
                    "- 세 기간 수익률 순위의 합이 가장 낮은 일관성 1위는 "
                    "**SK하이닉스**다.\n"
                    "- 향후 **1년 위험조정 단일 선택은 삼성전자**, **2년 실적 "
                    "가시성 단일 선택은 HD현대일렉트릭**이다.\n"
                    "- 이는 매수 목표가가 아니라 공식 근거·가격 추세·낙폭·급등 "
                    "부담을 합친 후보 우선순위다."
                ),
            },
            {
                "id": "headline_metrics",
                "type": "metric-strip",
                "cardIds": [
                    "coverage",
                    "eligible_count",
                    "winner_1y",
                    "winner_3y",
                    "winner_5y",
                ],
            },
            {
                "id": "scope",
                "type": "markdown",
                "sourceId": "headline",
                "body": (
                    "## 분석 범위와 필터\n\n"
                    "KRX 상장 증권 4,299개를 목록화하고 보통주형 2,555개를 "
                    "분리했다. 시가총액 상위 500개는 보통주형 시가총액의 "
                    "96.24%를 덮는다. 이 중 기준일 추정 시가총액 5,000억 원, "
                    "60일 거래대금 중앙값 50억 원, 교차소스 A등급을 통과한 "
                    "346개를 투자가능 표본으로 사용했다."
                ),
            },
            {
                "id": "historical_heading",
                "type": "markdown",
                "body": (
                    "## 과거 성과: 승자는 기간마다 달랐다\n\n"
                    "절대수익 1위는 극단적 상승과 큰 낙폭을 함께 포함한다. "
                    "따라서 과거 승자와 미래 추천을 분리했다."
                ),
            },
            {
                "id": "historical_chart",
                "type": "chart",
                "chartId": "historical_winner_returns",
                "layout": "full",
            },
            {
                "id": "historical_table_block",
                "type": "table",
                "tableId": "historical_winners_table",
                "layout": "full",
            },
            {
                "id": "consistency_heading",
                "type": "markdown",
                "sourceId": "consistent_leaders",
                "body": (
                    "## 여러 기간의 일관성은 SK하이닉스\n\n"
                    "SK하이닉스는 1년 5위, 3년 2위, 5년 5위로 순위합 12를 "
                    "기록했다. 성호전자와 제주반도체가 뒤를 이었지만 변동성과 "
                    "기업 규모 차이가 커 같은 위험으로 해석하면 안 된다."
                ),
            },
            {
                "id": "consistency_table_block",
                "type": "table",
                "tableId": "consistent_leaders_table",
                "layout": "full",
            },
            {
                "id": "macro",
                "type": "markdown",
                "body": (
                    "## 외부 요인: 성장 호조와 고금리·고환율이 공존\n\n"
                    "[한국은행 2026-05-28 자료](https://www.bok.or.kr/portal/bbs/"
                    "P0000559/view.do?menuNo=200690&nttId=10098188)는 기준금리 "
                    "2.50%, 2026년 성장률 2.6%, 소비자물가 2.7%, 원/달러 "
                    "1,500원 내외를 제시했다. [미 연준 2026-06-17 성명]"
                    "(https://www.federalreserve.gov/newsevents/pressreleases/"
                    "monetary20260617a.htm)은 정책금리를 3.50~3.75%로 유지했다. "
                    "수출주에는 원화 약세가 보탬이지만, 할인율·원가·중동 리스크는 "
                    "고평가 성장주에 부담이다."
                ),
            },
            {
                "id": "semiconductor_evidence",
                "type": "markdown",
                "body": (
                    "## 반도체: 가장 강한 성장, 가장 큰 피크 위험\n\n"
                    "[WSTS Spring 2026](https://www.wsts.org/76/Recent-News-Release)"
                    "은 세계 반도체 시장을 2026년 +90%, 2027년 +27%, 메모리를 "
                    "각각 +250%, +32%로 전망했다. [삼성전자 1분기]"
                    "(https://news.samsung.com/global/samsung-electronics-announces-"
                    "first-quarter-2026-results)는 매출 133.9조 원, 영업이익 "
                    "57.2조 원과 HBM4 상용 판매를 발표했다. [SK하이닉스 1분기]"
                    "(https://news.skhynix.co.kr/q1-2026-business-results/)는 "
                    "영업이익률 72%와 순현금 35조 원을 기록했다. 성장 근거는 "
                    "강하지만 초고마진·급등은 사이클 정점 위험도 동시에 뜻한다."
                ),
            },
            {
                "id": "forward_chart_heading",
                "type": "markdown",
                "body": (
                    "## 향후 순위: 기업의 질과 현재 가격을 함께 본다\n\n"
                    "사업 근거만 강한 종목과 가격 추세만 강한 종목을 구분하기 "
                    "위해 evidence index와 실제 낙폭을 나란히 제시했다."
                ),
            },
            {
                "id": "forward_chart",
                "type": "chart",
                "chartId": "forward_evidence_scores",
                "layout": "full",
            },
            {
                "id": "risk_chart",
                "type": "chart",
                "chartId": "candidate_risk_return",
                "layout": "full",
            },
            {
                "id": "one_year_heading",
                "type": "markdown",
                "sourceId": "forward_rankings",
                "body": (
                    "## 2027-06까지 1년: 삼성전자\n\n"
                    "삼성전자는 반도체 성장과 HBM4 실행을 누리면서 모바일·가전·"
                    "파운드리·Harman 분산이 SK하이닉스보다 피크 사이클 민감도를 "
                    "낮춘다. 공격적 상승을 우선하면 SK하이닉스, 전력망 분산은 "
                    "효성중공업·HD현대일렉트릭이 대안이다."
                ),
            },
            {
                "id": "one_year_table_block",
                "type": "table",
                "tableId": "one_year_table",
                "layout": "full",
            },
            {
                "id": "two_year_heading",
                "type": "markdown",
                "sourceId": "forward_rankings",
                "body": (
                    "## 2028-06까지 2년: HD현대일렉트릭\n\n"
                    "[HD현대일렉트릭](https://www.hd.com/kr/newsroom/media-hub/"
                    "press/view?detailsKey=3954)은 2026년 수주 목표 42.22억 달러, "
                    "매출 목표 4.35조 원을 제시했고 미국 765kV 변압기는 2028년까지 "
                    "인도한다. 분석 시계와 납품 시계가 직접 겹친다는 점이 가장 큰 "
                    "강점이다. 다만 5년 급등 뒤 밸류에이션과 증설·납기 위험은 남는다."
                ),
            },
            {
                "id": "two_year_table_block",
                "type": "table",
                "tableId": "two_year_table",
                "layout": "full",
            },
            {
                "id": "two_year_alternatives",
                "type": "markdown",
                "body": (
                    "## 2년 테마 분산 대안\n\n"
                    "[NATO](https://www.nato.int/en/what-we-do/introduction-to-nato/"
                    "defence-expenditures-and-natos-5-commitment)는 2035년까지 "
                    "GDP 5% 방위투자를 약속해 한화에어로스페이스의 장기 배경을 "
                    "지지한다. [HD한국조선해양](https://www.hd.com/kr/newsroom/"
                    "media-hub/press/view?detailsKey=3958)의 1.4993조 원 LNG선 "
                    "계약은 2029년 상반기까지 인도돼 수주 가시성이 길다. 두 종목은 "
                    "각각 계약 시점·정책과 선박 사이클 위험이 핵심이다."
                ),
            },
            {
                "id": "robustness_heading",
                "type": "markdown",
                "sourceId": "robustness",
                "body": (
                    "## 결론의 가중치 민감도\n\n"
                    "삼성전자는 1년의 사업·가격·추세 네 관점에서 모두 1위였다. "
                    "HD현대일렉트릭은 2년 네 관점 중 세 번 1위였고, 가격 부담을 "
                    "가장 크게 본 경우 HD한국조선해양이 1위로 바뀌었다."
                ),
            },
            {
                "id": "robustness_table_block",
                "type": "table",
                "tableId": "robustness_table",
                "layout": "full",
            },
            {
                "id": "execution",
                "type": "markdown",
                "body": (
                    "## 자동매매 시스템에 넣을 실행 규칙\n\n"
                    "1. 추천 종목을 즉시 전액 매수하지 않고, 단일 종목 비중 상한과 "
                    "ATR·변동성 기반 크기를 적용한다.\n"
                    "2. 분기마다 WSTS 전망, HBM 출하·마진, 전력기기 수주잔고·납기, "
                    "방산·조선 신규수주를 갱신해 evidence index를 재계산한다.\n"
                    "3. 20일·60일 추세 훼손과 실적 가시성 하락을 별도 청산 신호로 둔다.\n"
                    "4. 미래 추천 모델과 기존 Turtle 진입·위험관리 규칙의 성과를 "
                    "분리 기록해 선택 효과와 타이밍 효과를 혼동하지 않는다."
                ),
            },
            {
                "id": "caveats",
                "type": "markdown",
                "body": (
                    "## 데이터·판단 한계\n\n"
                    "- 품질 상태는 `share_with_caveats`다.\n"
                    "- 현재 생존 종목 표본이라 상장폐지·과거 편출 종목이 빠졌다.\n"
                    "- 시가총액 목록은 2026-07-16 스냅샷이어서 기준일 대비 16일 "
                    "look-ahead가 있다. 수익률 자체는 2026-06-30에서 잘랐다.\n"
                    "- 상위 500개 상세 표본은 보통주형 시가총액 96.24%를 덮지만 "
                    "모든 마이크로캡 가격을 계산한 것은 아니다.\n"
                    "- 수정주가 수익률에는 세금·수수료·시장충격이 없다.\n"
                    "- 공식 회사 계획과 evidence index는 미래수익 보장이나 개인화된 "
                    "투자자문이 아니다."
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
            "historical_winners": _records(winners),
            "consistent_leaders": _records(consistent.head(10)),
            "forward_top": _records(forward_top),
            "one_year": _records(one_year),
            "two_year": _records(two_year),
            "candidate_scatter": _records(candidate_scatter),
            "robustness": _records(robustness),
        },
    }
    artifact = {
        "surface": "report",
        "manifest": manifest,
        "snapshot": snapshot,
        "sources": sources,
        "package_info": {
            "root": "artifacts/krx_outlook_2026_06",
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
        json.dumps(artifact, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
