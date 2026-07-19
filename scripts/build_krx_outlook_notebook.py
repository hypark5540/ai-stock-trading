from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/krx_outlook_2026_06"
OUTPUT = ROOT / "notebooks/04_krx_stock_outlook_2026_06.ipynb"


def main() -> None:
    screen = pd.read_csv(
        ARTIFACTS / "investable_screen.csv",
        dtype={"ticker": str},
    )
    metadata = json.loads(
        (ARTIFACTS / "metadata.json").read_text(encoding="utf-8")
    )
    winners = []
    for period in ("1y", "3y", "5y"):
        row = screen.nlargest(1, f"return_{period}").iloc[0]
        winners.append(
            {
                "period": period,
                "name": row["name"],
                "return": row[f"return_{period}"],
            }
        )

    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {
        "name": "python",
        "version": "3.11+",
    }
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(
            "# 2026-06-30 기준 한국 주식 전수 스크리닝과 1년·2년 전망"
        ),
        nbf.v4.new_markdown_cell(
            f"""## tl;dr

- KRX 상장 종목 **{metadata['listed_instruments']:,}개**를 목록화하고,
  보통주형 **{metadata['common_stock_screen']:,}개** 중 현재 시가총액 상위
  500개를 상세 교차검증했다. 이 표본은 보통주형 시가총액의
  **{metadata['detailed_market_cap_coverage']:.2%}**를 덮는다.
- 거래가능성 필터를 통과한 **{metadata['eligible_investable_screen']:,}개** 중
  1년 최고는 **{winners[0]['name']} {winners[0]['return']:.2%}**,
  3년 최고는 **{winners[1]['name']} {winners[1]['return']:.2%}**,
  5년 최고는 **{winners[2]['name']} {winners[2]['return']:.2%}**다.
- 세 기간 순위의 합이 가장 낮은 일관성 1위는 **SK하이닉스**다.
- 공식 산업·회사 근거와 가격 위험을 합친 evidence index의 단일 선택은
  **1년 삼성전자**, **2년 HD현대일렉트릭**이다.
- 미래 점수는 목표수익률이나 확률예측이 아니다. 공식 근거가 강한 후보를
  비교하기 위한 우선순위 지수이며, 급등 뒤 밸류에이션·사이클 반전 위험은
  별도로 관리해야 한다.
"""
        ),
        nbf.v4.new_markdown_cell(
            """## Context & Methods

분석 기준일은 2026-06-30이다. Naver 시가총액 목록으로 KOSPI·KOSDAQ
상장 증권을 목록화하고, 우선주·SPAC·REIT를 제외한 뒤 시가총액 상위
500개를 Yahoo 수정주가와 Naver 원주가로 교차검증했다.

### 투자가능성 필터

- 2026-06-30 추정 시가총액 5,000억 원 이상
- 최근 60거래일 거래대금 중앙값 50억 원 이상
- Yahoo–Naver 기준일 종가 교차검증 A등급
- 1년 수익률 계산 가능

### 미래 evidence index

사업 요인은 2026-06-30 이전 공식 자료만 보고 1–5점으로 명시했다.
1년 지수는 구조적 수요 25%, 실적·수주 가시성 25%, 재무·사업 회복력
20%, 1년 모멘텀 15%, 낙폭 통제 10%, 급등 부담 안전성 5%다.
2년 지수는 구조적 수요 35%, 가시성 35%, 회복력 20%, 급등 부담과
낙폭 통제를 각각 5% 반영한다. 점수는 예측수익률이 아니다.
"""
        ),
        nbf.v4.new_code_cell(
            """import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "artifacts/krx_outlook_2026_06").exists():
    ROOT = ROOT.parent
ARTIFACTS = ROOT / "artifacts/krx_outlook_2026_06"

screen = pd.read_csv(
    ARTIFACTS / "investable_screen.csv",
    dtype={"ticker": str},
)
all_prices = pd.read_csv(
    ARTIFACTS / "cross_section_all.csv",
    dtype={"ticker": str},
)
metadata = json.loads(
    (ARTIFACTS / "metadata.json").read_text(encoding="utf-8")
)
"""
        ),
        nbf.v4.new_markdown_cell("## Data Quality"),
        nbf.v4.new_code_cell(
            """quality_checks = {
    "eligible rows": len(screen),
    "unique eligible tickers": screen["ticker"].nunique(),
    "detailed rows": len(all_prices),
    "A-grade detailed rows": int(all_prices["quality_grade"].eq("A").sum()),
    "Q-grade detailed rows": int(all_prices["quality_grade"].eq("Q").sum()),
    "market-cap coverage": metadata["detailed_market_cap_coverage"],
    "analysis cutoff": metadata["analysis_as_of"],
}

assert len(screen) == metadata["eligible_investable_screen"]
assert screen["ticker"].is_unique
assert screen["quality_grade"].eq("A").all()
assert screen["return_1y"].notna().all()
assert screen["end_close_disagreement_bps"].abs().max() <= 2
assert all_prices["quality_grade"].value_counts().to_dict() == {"A": 499, "Q": 1}

pd.Series(quality_checks, name="value").to_frame()
"""
        ),
        nbf.v4.new_markdown_cell(
            """### 품질 판정

`share_with_caveats`. 기준일 종가는 499/500개에서 두 소스가 2bp 이내였지만,
현재 생존 종목만 포함하는 생존편향이 있다. 시가총액 목록은 기준일 이후
2026-07-16 스냅샷이어서 종목 선정에 16일의 look-ahead가 있으며,
6월 말 시가총액은 현재 주식수로 역산했다. 상세 가격 분석은 모든
마이크로캡이 아니라 보통주형 시가총액의 96.24%를 덮는 상위 500개다.
"""
        ),
        nbf.v4.new_markdown_cell("## Historical Results"),
        nbf.v4.new_code_cell(
            """winner_rows = []
top_rows = []
for order, period in enumerate(("1y", "3y", "5y"), start=1):
    value = f"return_{period}"
    ranked = screen.loc[screen[value].notna()].nlargest(25, value).copy()
    ranked["period"] = period
    ranked["period_label"] = {"1y": "1년", "3y": "3년", "5y": "5년"}[period]
    ranked["period_order"] = order
    ranked["period_return"] = ranked[value]
    ranked["period_sharpe"] = ranked[f"sharpe_{period}"]
    ranked["period_max_drawdown"] = ranked[f"max_drawdown_{period}"]
    ranked["rank"] = range(1, len(ranked) + 1)
    top_rows.append(
        ranked[
            [
                "period",
                "period_label",
                "period_order",
                "rank",
                "ticker",
                "name",
                "period_return",
                "period_sharpe",
                "period_max_drawdown",
            ]
        ]
    )
    winner_rows.append(top_rows[-1].iloc[0].to_dict())

historical_top25 = pd.concat(top_rows, ignore_index=True)
historical_winners = pd.DataFrame(winner_rows)
historical_top25.to_csv(
    ARTIFACTS / "historical_top25_by_period.csv",
    index=False,
)
historical_winners.to_csv(
    ARTIFACTS / "historical_period_winners.csv",
    index=False,
)
historical_winners
"""
        ),
        nbf.v4.new_code_cell(
            """complete = screen.dropna(subset=["return_1y", "return_3y", "return_5y"]).copy()
for period in ("1y", "3y", "5y"):
    complete[f"rank_{period}"] = complete[f"return_{period}"].rank(
        ascending=False,
        method="min",
    )
complete["rank_sum"] = complete[
    ["rank_1y", "rank_3y", "rank_5y"]
].sum(axis=1)
consistent = complete.sort_values(
    ["rank_sum", "rank_1y", "ticker"]
).head(10).copy()
consistent["consistency_rank"] = range(1, len(consistent) + 1)
consistent[
    [
        "consistency_rank",
        "ticker",
        "name",
        "rank_1y",
        "rank_3y",
        "rank_5y",
        "rank_sum",
        "return_1y",
        "return_3y",
        "return_5y",
    ]
].to_csv(ARTIFACTS / "consistent_leaders.csv", index=False)
consistent[
    [
        "consistency_rank",
        "ticker",
        "name",
        "rank_1y",
        "rank_3y",
        "rank_5y",
        "rank_sum",
        "return_1y",
        "return_3y",
        "return_5y",
    ]
].head()
"""
        ),
        nbf.v4.new_code_cell(
            """fig, ax = plt.subplots(figsize=(9, 4.8))
bars = ax.bar(
    historical_winners["period_label"],
    historical_winners["period_return"] * 100,
    color=["#2E6F9E", "#3B8C6E", "#C27A2C"],
)
ax.set_title("Best realized total return by lookback window")
ax.set_ylabel("Total return (%)")
ax.grid(axis="y", alpha=0.2)
for bar, name, value in zip(
    bars,
    historical_winners["name"],
    historical_winners["period_return"],
    strict=True,
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{name}\\n{value:.0%}",
        ha="center",
        va="bottom",
    )
plt.tight_layout()
plt.show()
"""
        ),
        nbf.v4.new_markdown_cell(
            """### Historical interpretation

- 1년 성호전자는 절대수익 1위지만 최대낙폭도 약 47%다. 과거 승자이지
  자동으로 미래 1위 후보가 되는 것은 아니다.
- 3년 SK스퀘어는 상장 후 강한 재평가를 반영하지만 5년 완전 표본이 없다.
- 5년 HD현대일렉트릭은 장기 승자지만 장기 급등만큼 가격 부담도 커졌다.
- SK하이닉스는 1·3·5년 순위 합이 가장 낮아 기간 일관성은 가장 높다.
"""
        ),
        nbf.v4.new_markdown_cell("## Forward Evidence Inputs"),
        nbf.v4.new_code_cell(
            """candidate_inputs = pd.DataFrame(
    [
        {
            "ticker": "005930",
            "theme": "AI 메모리·종합 반도체",
            "structural_demand": 5.0,
            "visibility": 4.7,
            "resilience": 5.0,
            "role_1y": "위험조정 단일 선택",
            "role_2y": "반도체 코어",
            "thesis": "HBM4 상용화와 메모리 호황을 모바일·파운드리·Harman 분산이 보완",
            "key_risk": "HBM 실행 지연, 메모리 가격 반전, 관세·원가 압력",
        },
        {
            "ticker": "000660",
            "theme": "AI 메모리",
            "structural_demand": 5.0,
            "visibility": 4.8,
            "resilience": 4.5,
            "role_1y": "공격적 상승 선택",
            "role_2y": "사이클 고베타",
            "thesis": "HBM 리더십, 2026년 1분기 사상 최대 실적과 순현금",
            "key_risk": "72% 영업이익률과 1년 급등이 암시하는 피크 사이클 위험",
        },
        {
            "ticker": "267260",
            "theme": "전력망·AI 데이터센터",
            "structural_demand": 5.0,
            "visibility": 5.0,
            "resilience": 4.2,
            "role_1y": "전력 인프라 대안",
            "role_2y": "위험조정 단일 선택",
            "thesis": "글로벌 전력망 증설과 2028년까지 이어지는 765kV 납품",
            "key_risk": "5년 급등 뒤 밸류에이션, 증설·납기 실행 위험",
        },
        {
            "ticker": "298040",
            "theme": "전력망·AI 데이터센터",
            "structural_demand": 5.0,
            "visibility": 4.6,
            "resilience": 4.0,
            "role_1y": "고베타 전력기기",
            "role_2y": "고베타 전력기기",
            "thesis": "북미 전력기기 부족과 변압기·전력 솔루션 수요",
            "key_risk": "3·5년 극단적 급등과 가격 변동성",
        },
        {
            "ticker": "010120",
            "theme": "전력망·자동화",
            "structural_demand": 5.0,
            "visibility": 4.6,
            "resilience": 4.0,
            "role_1y": "전력기기 대안",
            "role_2y": "전력기기 대안",
            "thesis": "전력망 투자와 데이터센터 전력 수요의 동시 수혜",
            "key_risk": "장기 급등과 수주 기대의 선반영",
        },
        {
            "ticker": "012450",
            "theme": "방산·우주",
            "structural_demand": 4.8,
            "visibility": 4.7,
            "resilience": 4.2,
            "role_1y": "방산 위성 후보",
            "role_2y": "방산 1순위",
            "thesis": "NATO 지출 상향과 유럽 현지생산·수출 계약의 다년 인도",
            "key_risk": "계약 시점 지연, 지정학·정책 변화, 프로젝트 원가",
        },
        {
            "ticker": "009540",
            "theme": "LNG·친환경 선박",
            "structural_demand": 4.5,
            "visibility": 4.7,
            "resilience": 4.2,
            "role_1y": "역발상 수주 후보",
            "role_2y": "조선 1순위",
            "thesis": "고부가 LNG선 수주가 2029년 인도까지 매출 가시성을 제공",
            "key_risk": "선박 공급 증가, 원가·환율, 수주 사이클 둔화",
        },
        {
            "ticker": "207940",
            "theme": "바이오 CDMO",
            "structural_demand": 4.0,
            "visibility": 4.6,
            "resilience": 5.0,
            "role_1y": "방어적 분산",
            "role_2y": "방어적 성장",
            "thesis": "1~4공장 가동과 미국 생산시설 편입으로 글로벌 공급망 분산",
            "key_risk": "신규 설비 램프업, 수주 집중, 규제·환율",
        },
        {
            "ticker": "105560",
            "theme": "금융·주주환원",
            "structural_demand": 3.6,
            "visibility": 4.5,
            "resilience": 4.7,
            "role_1y": "가치·환원 분산",
            "role_2y": "현금흐름 분산",
            "thesis": "높은 ROE와 자사주 소각·균등배당이 주당가치 상승을 지원",
            "key_risk": "신용비용, 원화·금리 변동, 규제",
        },
        {
            "ticker": "034020",
            "theme": "원전·가스터빈",
            "structural_demand": 5.0,
            "visibility": 3.8,
            "resilience": 3.5,
            "role_1y": "옵션형 후보",
            "role_2y": "전력 공급 옵션",
            "thesis": "원전과 미국 데이터센터용 가스터빈 수주의 동시 옵션",
            "key_risk": "긴 납기, 프로젝트 실행, 높은 이익 기대 선반영",
        },
        {
            "ticker": "005380",
            "theme": "자동차·전동화",
            "structural_demand": 3.8,
            "visibility": 3.8,
            "resilience": 4.2,
            "role_1y": "경기민감 분산",
            "role_2y": "전동화 분산",
            "thesis": "전동화 판매 성장과 제품 믹스, 글로벌 생산 분산",
            "key_risk": "관세, 경기 둔화, 가격 경쟁",
        },
        {
            "ticker": "009150",
            "theme": "AI 부품·MLCC",
            "structural_demand": 4.7,
            "visibility": 4.2,
            "resilience": 4.0,
            "role_1y": "모멘텀 후보",
            "role_2y": "과열 관찰",
            "thesis": "AI 서버·전장 부품 수요와 강한 가격 모멘텀",
            "key_risk": "1년 16배 급등으로 작은 실적 실망에도 큰 멀티플 압축 가능",
        },
    ]
)

candidate_inputs
"""
        ),
        nbf.v4.new_markdown_cell("## Forward Rankings"),
        nbf.v4.new_code_cell(
            """rank_base = screen.copy()
rank_base["momentum_score_1y"] = rank_base["return_1y"].rank(pct=True) * 5
rank_base["drawdown_control_score"] = (
    rank_base["max_drawdown_1y"].rank(pct=True) * 5
)
positive_return = rank_base["return_1y"].clip(lower=0)
rank_base["extension_safety_score"] = 5 * np.exp(
    -np.maximum(positive_return - 1, 0) / 4
)

candidates = candidate_inputs.merge(
    rank_base[
        [
            "ticker",
            "name",
            "return_1y",
            "return_3y",
            "return_5y",
            "sharpe_1y",
            "max_drawdown_1y",
            "quantitative_score",
            "momentum_score_1y",
            "drawdown_control_score",
            "extension_safety_score",
        ]
    ],
    on="ticker",
    how="left",
    validate="one_to_one",
)
assert candidates["name"].notna().all()

candidates["evidence_score_1y"] = 20 * (
    0.25 * candidates["structural_demand"]
    + 0.25 * candidates["visibility"]
    + 0.20 * candidates["resilience"]
    + 0.15 * candidates["momentum_score_1y"]
    + 0.10 * candidates["drawdown_control_score"]
    + 0.05 * candidates["extension_safety_score"]
)
candidates["evidence_score_2y"] = 20 * (
    0.35 * candidates["structural_demand"]
    + 0.35 * candidates["visibility"]
    + 0.20 * candidates["resilience"]
    + 0.05 * candidates["drawdown_control_score"]
    + 0.05 * candidates["extension_safety_score"]
)
candidates["rank_1y"] = candidates["evidence_score_1y"].rank(
    ascending=False,
    method="min",
).astype(int)
candidates["rank_2y"] = candidates["evidence_score_2y"].rank(
    ascending=False,
    method="min",
).astype(int)
candidates.to_csv(ARTIFACTS / "outlook_candidates.csv", index=False)

one_year = (
    candidates.sort_values(["rank_1y", "ticker"])
    .head(8)
    .assign(horizon="1년", evidence_score=lambda x: x["evidence_score_1y"])
)
two_year = (
    candidates.sort_values(["rank_2y", "ticker"])
    .head(8)
    .assign(horizon="2년", evidence_score=lambda x: x["evidence_score_2y"])
)
forward_rankings = pd.concat([one_year, two_year], ignore_index=True)
forward_rankings["horizon_rank"] = forward_rankings.groupby(
    "horizon"
)["evidence_score"].rank(ascending=False, method="min").astype(int)
forward_rankings.to_csv(
    ARTIFACTS / "forward_rankings.csv",
    index=False,
)

display(
    one_year[
        [
            "rank_1y",
            "ticker",
            "name",
            "evidence_score_1y",
            "return_1y",
            "max_drawdown_1y",
            "role_1y",
            "key_risk",
        ]
    ].head(5)
)
display(
    two_year[
        [
            "rank_2y",
            "ticker",
            "name",
            "evidence_score_2y",
            "return_1y",
            "max_drawdown_1y",
            "role_2y",
            "key_risk",
        ]
    ].head(5)
)
"""
        ),
        nbf.v4.new_code_cell(
            """fig, ax = plt.subplots(figsize=(10, 6))
theme_colors = {
    "AI 메모리·종합 반도체": "#2E6F9E",
    "AI 메모리": "#2E6F9E",
    "전력망·AI 데이터센터": "#C27A2C",
    "전력망·자동화": "#C27A2C",
    "방산·우주": "#7B5AA6",
    "LNG·친환경 선박": "#3B8C6E",
    "바이오 CDMO": "#4F8F8B",
    "금융·주주환원": "#6B7280",
    "원전·가스터빈": "#A6574B",
    "자동차·전동화": "#78716C",
    "AI 부품·MLCC": "#8A6D3B",
}
for _, row in candidates.iterrows():
    ax.scatter(
        row["max_drawdown_1y"] * 100,
        row["return_1y"] * 100,
        s=65,
        color=theme_colors[row["theme"]],
        alpha=0.9,
    )
    ax.annotate(
        row["name"],
        (row["max_drawdown_1y"] * 100, row["return_1y"] * 100),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8,
    )
ax.set_title("Forward candidates: one-year return versus maximum drawdown")
ax.set_xlabel("One-year maximum drawdown (%)")
ax.set_ylabel("One-year total return (%)")
ax.grid(alpha=0.2)
plt.tight_layout()
plt.show()
"""
        ),
        nbf.v4.new_markdown_cell(
            """## Robustness Checks

정성 입력의 가중치에 따라 순위가 얼마나 달라지는지 세 가지 관점으로
확인한다. 단일 숫자에 과도한 의미를 두지 않고, 상위권에 반복해서 남는지를
보는 검사다.
"""
        ),
        nbf.v4.new_code_cell(
            """one_year_scenarios = {
    "baseline": {
        "structural_demand": 0.25,
        "visibility": 0.25,
        "resilience": 0.20,
        "momentum_score_1y": 0.15,
        "drawdown_control_score": 0.10,
        "extension_safety_score": 0.05,
    },
    "business_focus": {
        "structural_demand": 0.30,
        "visibility": 0.30,
        "resilience": 0.25,
        "momentum_score_1y": 0.05,
        "drawdown_control_score": 0.05,
        "extension_safety_score": 0.05,
    },
    "price_discipline": {
        "structural_demand": 0.20,
        "visibility": 0.20,
        "resilience": 0.20,
        "momentum_score_1y": 0.10,
        "drawdown_control_score": 0.15,
        "extension_safety_score": 0.15,
    },
    "trend_focus": {
        "structural_demand": 0.20,
        "visibility": 0.20,
        "resilience": 0.15,
        "momentum_score_1y": 0.30,
        "drawdown_control_score": 0.10,
        "extension_safety_score": 0.05,
    },
}
two_year_scenarios = {
    "baseline": {
        "structural_demand": 0.35,
        "visibility": 0.35,
        "resilience": 0.20,
        "drawdown_control_score": 0.05,
        "extension_safety_score": 0.05,
    },
    "visibility_focus": {
        "structural_demand": 0.25,
        "visibility": 0.45,
        "resilience": 0.20,
        "drawdown_control_score": 0.05,
        "extension_safety_score": 0.05,
    },
    "price_discipline": {
        "structural_demand": 0.25,
        "visibility": 0.25,
        "resilience": 0.20,
        "drawdown_control_score": 0.15,
        "extension_safety_score": 0.15,
    },
    "structural_focus": {
        "structural_demand": 0.45,
        "visibility": 0.25,
        "resilience": 0.15,
        "drawdown_control_score": 0.05,
        "extension_safety_score": 0.10,
    },
}

scenario_rows = []
for horizon, scenarios in [
    ("1년", one_year_scenarios),
    ("2년", two_year_scenarios),
]:
    for scenario, weights in scenarios.items():
        values = sum(candidates[column] * weight for column, weight in weights.items())
        order = candidates.assign(score=values * 20).sort_values(
            ["score", "ticker"],
            ascending=[False, True],
        )
        for rank, (_, row) in enumerate(order.head(5).iterrows(), start=1):
            scenario_rows.append(
                {
                    "horizon": horizon,
                    "scenario": scenario,
                    "rank": rank,
                    "ticker": row["ticker"],
                    "name": row["name"],
                    "score": row["score"],
                }
            )

scenario_rankings = pd.DataFrame(scenario_rows)
scenario_rankings.to_csv(
    ARTIFACTS / "forward_rank_sensitivity.csv",
    index=False,
)
display(
    scenario_rankings.query("rank == 1").sort_values(
        ["horizon", "scenario"]
    )
)
"""
        ),
        nbf.v4.new_markdown_cell(
            """## External Evidence

- WSTS Spring 2026은 세계 반도체 시장을 2026년 +90%, 2027년 +27%로
  전망했고 메모리는 각각 +250%, +32%로 제시했다.
- 삼성전자는 2026년 1분기 매출 133.9조 원, 영업이익 57.2조 원과
  HBM4 상용 판매를 발표했다.
- SK하이닉스는 같은 분기 매출 52.6조 원, 영업이익 37.6조 원,
  영업이익률 72%, 순현금 35조 원을 발표했다.
- HD현대일렉트릭은 2026년 수주 목표 42.22억 달러와 매출 목표
  4.35조 원을 제시했고 미국 765kV 변압기는 2028년까지 인도한다.
- NATO의 2035년 GDP 5% 방위 지출 약속은 유럽 방산 수요의 장기
  배경이지만 개별 계약의 실적 인식 시점은 달라질 수 있다.
- HD한국조선해양의 2026년 1월 LNG선 4척 계약은 1.4993조 원이고
  2029년 상반기까지 인도한다.
"""
        ),
        nbf.v4.new_markdown_cell(
            """## Recommendations

### 2027-06까지 1년

단일 위험조정 선택은 **삼성전자**다. 산업 성장과 HBM4 실행을 누리면서
사업 다각화가 SK하이닉스의 피크 사이클 위험을 일부 낮춘다.
절대 상승 잠재력을 더 중시하면 **SK하이닉스**, 전력 인프라 분산은
**HD현대일렉트릭**이 대안이다.

### 2028-06까지 2년

단일 선택은 **HD현대일렉트릭**이다. 2028년 납품과 생산 증설이 분석
기간에 직접 걸쳐 있어 실적 가시성이 가장 선명하다. 테마 분산 대안은
**한화에어로스페이스**, **HD한국조선해양**이다.

실행은 한 번에 매수하는 결론이 아니다. 분기 실적·수주잔고·가격 추세가
훼손되면 순위를 다시 계산하고, 단일 종목 비중 상한과 변동성 기반
포지션 크기를 함께 적용해야 한다.
"""
        ),
        nbf.v4.new_markdown_cell(
            """## Caveats

- 상장폐지·과거 편출 종목이 빠진 현재 생존 종목 표본이다.
- 기준일 이후 시가총액 스냅샷을 종목 선정에 썼으므로 16일 look-ahead가
  있다. 다만 가격 수익률은 2026-06-30에서 잘랐다.
- 수정주가는 배당·분할을 반영한 총수익 근사다. 세금·수수료·시장충격은
  포함하지 않았다.
- 공식 기업 자료의 미래 계획은 회사 전망이며 실제 실적과 다를 수 있다.
- evidence index의 사업 점수는 명시적이지만 정성 판단이다. 재현 가능하되
  객관적 확률 예측이나 투자자문은 아니다.
"""
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
