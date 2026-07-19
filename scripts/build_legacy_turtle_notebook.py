from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/legacy_turtle"
OUTPUT = ROOT / "notebooks/02_legacy_turtle_backtest.ipynb"


def _row(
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


def main() -> None:
    summary = json.loads((ARTIFACTS / "summary.json").read_text(encoding="utf-8"))
    scorecard = pd.read_csv(ARTIFACTS / "scorecard.csv")
    fixed_five = _row(scorecard, "5y_fresh", "legacy_fixed_30")
    fixed_one = _row(scorecard, "1y_fresh", "legacy_fixed_30")
    fixed_carry = _row(scorecard, "1y_carry", "legacy_fixed_30")
    literal_five = _row(scorecard, "5y_fresh", "legacy_as_written_30")
    benchmark_five = _row(scorecard, "5y_fresh", "benchmark_kodex200")
    data = summary["data"]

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
            "# 기존 TurtleTrader: 최근 5년·1년 재현 백테스트"
        ),
        nbf.v4.new_markdown_cell(
            f"""## tl;dr

- 평가 데이터는 **{data['observed_start']}~{data['observed_end']}**이고,
  5년 fresh-start는 **{fixed_five['start']}~{fixed_five['end']}**이다.
- 보유종목 감시 누락만 고친 30종목판의 5년 총수익은
  **{fixed_five['total_return']:.2%}**, Sharpe **{fixed_five['sharpe']:.2f}**,
  최대낙폭 **{fixed_five['max_drawdown']:.2%}**다.
- 최근 1년을 현금에서 새로 시작하면 **{fixed_one['total_return']:.2%}**,
  5년 운용 상태를 이어받은 마지막 1년은 **{fixed_carry['total_return']:.2%}**다.
- 원본 코드의 감시 누락까지 보존한 5년 값은
  **{literal_five['total_return']:.2%}**지만, 보유종목을
  **{int(literal_five['ignored_position_days']):,} position-days** 방치한 결과라
  전략 성과로 해석하면 안 된다.
- 같은 기간 KODEX 200 매수보유는 **{benchmark_five['total_return']:.2%}**다.
"""
        ),
        nbf.v4.new_markdown_cell(
            f"""## Context & Methods

대상은 legacy commit `{summary['legacy_source']['commit']}`의 실제 실행 경로인
`server.js → TradingManager → TurtleTrader`다. 선언만 되고 사용되지 않은 55일
System 2와 피라미딩은 제외했다.

### 실행 규칙

- 직전 20거래일 고가 장중 돌파 매수, 직전 20거래일 저가 또는 `2 × ATR14` stop 청산
- ATR14는 직전 13개 완료 TR과 결정론적 장중 경로의 현재 부분봉 TR로 계산
- 가용현금의 1% 위험예산, 종목당 가용현금 10% 목표상한, 정수주, 최대 4종목
- 원본의 최소 1주 규칙이 목표상한보다 우선해 고가주는 10%를 초과할 수 있음
- 장전 동적 순위에서 앞선 4종목만 신규 진입 대상으로 사용
- 시작자금 ₩10,000,000, 수수료·슬리피지·유효일자별 매도세 반영

### 일봉 근사

원본은 1분마다 감시하지만 본 자료는 일봉이다. 상승봉은 `O-L-H-C`, 하락봉은
`O-H-L-C` 순서로 놓고, 오늘 고가가 올린 trailing stop은 다음 거래일부터
유효하게 했다. 정확한 분봉 재현이 아니라 결정론적 daily-event proxy다.
"""
        ),
        nbf.v4.new_code_cell(
            """import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "artifacts/legacy_turtle").exists():
    ROOT = ROOT.parent
ARTIFACTS = ROOT / "artifacts/legacy_turtle"

summary = json.loads((ARTIFACTS / "summary.json").read_text(encoding="utf-8"))
quality = json.loads((ARTIFACTS / "data_quality.json").read_text(encoding="utf-8"))
scorecard = pd.read_csv(ARTIFACTS / "scorecard.csv")
daily = pd.read_parquet(ARTIFACTS / "daily_equity.parquet")
trades = pd.read_parquet(ARTIFACTS / "trades.parquet")
positions = pd.read_csv(ARTIFACTS / "open_positions.csv")

strategy_labels = {
    "legacy_fixed_30": "의도 규칙 30종목",
    "legacy_as_written_30": "원본 버그 보존 30종목",
    "legacy_fixed_8_runbook": "실행문서 8종목",
    "benchmark_kodex200": "KODEX 200",
}
"""
        ),
        nbf.v4.new_markdown_cell("## Data"),
        nbf.v4.new_code_cell(
            """pd.DataFrame({
    "value": {
        "rows": quality["row_count"],
        "tickers": quality["ticker_count"],
        "observed_start": quality["observed_start"],
        "observed_end": quality["observed_end"],
        "quality_status": summary["data"]["quality_status"],
        "naver_repaired_rows": summary["data"]["repaired_from_naver_rows"],
        "excluded_source_wide_sessions": ", ".join(
            summary["data"]["excluded_source_wide_sessions"]
        ),
    }
})"""
        ),
        nbf.v4.new_code_cell(
            """pd.DataFrame(quality["issues"])[
    ["severity", "check", "evidence", "ticker"]
]"""
        ),
        nbf.v4.new_markdown_cell("## Reconciliation Checks"),
        nbf.v4.new_code_cell(
            """fresh = scorecard[scorecard["window"].isin(["5y_fresh", "1y_fresh"])]
terminal = (
    daily.sort_values("date")
    .groupby(["window", "strategy"], as_index=False)
    .tail(1)[["window", "strategy", "equity"]]
    .rename(columns={"equity": "daily_terminal_equity"})
)
trade_costs = (
    trades.groupby(["window", "strategy"], as_index=False)["cost_krw"]
    .sum()
    .rename(columns={"cost_krw": "trade_cost_sum"})
)
reconciled = fresh.merge(terminal, on=["window", "strategy"]).merge(
    trade_costs, on=["window", "strategy"], how="left"
)
reconciled["trade_cost_sum"] = reconciled["trade_cost_sum"].fillna(0)
reconciled["equity_diff_krw"] = (
    reconciled["final_equity_krw"] - reconciled["daily_terminal_equity"]
)
reconciled["cost_diff_krw"] = (
    reconciled["total_cost_krw"] - reconciled["trade_cost_sum"]
)
assert np.allclose(reconciled["equity_diff_krw"], 0, atol=1e-6)
assert np.allclose(reconciled["cost_diff_krw"], 0, atol=1e-6)
assert daily["position_count"].max() <= 4
reconciled[
    ["window", "strategy", "equity_diff_krw", "cost_diff_krw"]
]"""
        ),
        nbf.v4.new_markdown_cell("## Results"),
        nbf.v4.new_code_cell(
            """columns = [
    "window", "strategy", "total_return", "cagr", "sharpe",
    "max_drawdown", "average_gross_exposure", "closed_trades",
    "closed_trade_win_rate", "entry_cash_cap_breaches",
    "max_entry_cash_fraction", "total_cost_krw", "ignored_position_days",
]
display_scorecard = scorecard[columns].copy()
display_scorecard["strategy"] = display_scorecard["strategy"].map(strategy_labels)
display_scorecard"""
        ),
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(2, 1, figsize=(14, 10))
for axis, window in zip(axes, ["5y_fresh", "1y_fresh"], strict=True):
    subset = daily[daily["window"].eq(window)].copy()
    for strategy, rows in subset.groupby("strategy"):
        rows = rows.sort_values("date")
        axis.plot(
            pd.to_datetime(rows["date"]),
            rows["equity"] / 10_000_000 * 100,
            label=strategy_labels[strategy],
            linestyle="--" if strategy == "benchmark_kodex200" else "-",
        )
    axis.axhline(100, color="#9aa0a6", linewidth=0.8)
    axis.set_title(f"{window}: 순자산 지수")
    axis.set_ylabel("시작 = 100")
    axis.grid(alpha=0.2)
    axis.legend(ncol=2, frameon=False)
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(2, 1, figsize=(14, 9))
for axis, window in zip(axes, ["5y_fresh", "1y_fresh"], strict=True):
    subset = daily[daily["window"].eq(window)].copy()
    for strategy, rows in subset.groupby("strategy"):
        rows = rows.sort_values("date")
        equity = pd.concat([
            pd.Series([10_000_000.0]),
            rows["equity"].reset_index(drop=True),
        ], ignore_index=True)
        drawdown = equity / equity.cummax() - 1
        axis.plot(
            pd.to_datetime(rows["date"]),
            drawdown.iloc[1:],
            label=strategy_labels[strategy],
            linestyle="--" if strategy == "benchmark_kodex200" else "-",
        )
    axis.axhline(0, color="#9aa0a6", linewidth=0.8)
    axis.set_title(f"{window}: 직전 고점 대비 낙폭")
    axis.set_ylabel("낙폭")
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    axis.grid(alpha=0.2)
    axis.legend(ncol=2, frameon=False)
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_code_cell(
            """scorecard.loc[
    scorecard["window"].isin(["5y_fresh", "1y_fresh"]),
    [
        "window", "strategy", "annual_turnover", "total_cost_krw",
        "closed_trades", "profit_factor", "entry_cash_cap_breaches",
        "max_entry_cash_fraction", "ignored_position_days",
    ],
].sort_values(["window", "total_cost_krw"], ascending=[True, False])"""
        ),
        nbf.v4.new_markdown_cell(
            f"""## Takeaways

1. 주 판단값인 `legacy_fixed_30`은 5년에 **{fixed_five['total_return']:.2%}**로
   손실이었고 KODEX 200보다 **{fixed_five['excess_total_return_vs_benchmark']:.2%}p**
   뒤졌다. 평균 총노출이 **{fixed_five['average_gross_exposure']:.2%}**에 그쳐
   강한 상승장의 대부분을 현금으로 보냈다.
2. 최근 1년 fresh-start는 **{fixed_one['total_return']:.2%}**로 양수였지만,
   KODEX 200 **{fixed_one['benchmark_total_return']:.2%}**에는 크게 못 미쳤다.
3. 원본 버그 보존판은 포지션 감시 누락 때문에 거래 수와 비용이 비정상적으로 줄어든다.
   이 결과는 “더 좋은 전략”이 아니라 실행 결함의 효과다.
4. 다음 검증은 point-in-time KRX 유니버스와 분봉/틱 체결로 동일 규칙을 재실행하고,
   그 뒤 최소 60거래일 shadow/paper 성과를 새 표본으로 모으는 것이다.
"""
        ),
        nbf.v4.new_markdown_cell(
            """## Caveats

- 현재 생존 종목 고정 유니버스라 상장폐지·과거 편출 종목이 빠진다.
- 수정 일봉은 총수익 가격 근사이며 실제 주문 호가, 부분체결, VI 순서를 담지 못한다.
- Naver 보완 행과 소스 공통 누락 거래일은 `data_quality.json`에 기록되어 있다.
- 기말 포지션은 종가 평가하고 강제 청산 비용은 빼지 않았다.
- 이미 결과를 본 역사 백테스트이므로 향후 수익 보장이나 미관측 검증이 아니다.
"""
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
