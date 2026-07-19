from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def plot_equity_curves(equity_curves: pd.DataFrame, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    normalized = equity_curves.div(equity_curves.ffill().bfill().iloc[0]).mul(100)
    fig, axis = plt.subplots(figsize=(14, 8))
    for column in normalized.columns:
        emphasize = column in {"ml_meta", "rule_ensemble", "benchmark_kodex200"}
        axis.plot(
            normalized.index,
            normalized[column],
            label=column,
            linewidth=2.4 if emphasize else 1.0,
            alpha=1.0 if emphasize else 0.60,
        )
    axis.axhline(100, color="#666666", linewidth=0.8)
    axis.set_title("Five-year-input walk-forward comparison (net of modeled costs)")
    axis.set_ylabel("Equity index (window start = 100)")
    axis.grid(alpha=0.2)
    axis.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_risk_return(metrics: pd.DataFrame, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(11, 7))
    label_offsets = {
        "dual_ma": (5, 10),
        "absolute_momentum": (5, -12),
        "turtle_s1": (5, 10),
        "turtle_s2": (5, -12),
        "benchmark_kodex200": (5, 8),
        "cross_sectional_momentum": (5, 8),
    }
    for row in metrics.itertuples(index=False):
        emphasize = row.strategy in {"ml_meta", "rule_ensemble", "benchmark_kodex200"}
        axis.scatter(
            row.annual_volatility,
            row.cagr,
            s=90 if emphasize else 45,
            alpha=1.0 if emphasize else 0.7,
        )
        axis.annotate(
            row.strategy,
            (row.annual_volatility, row.cagr),
            xytext=label_offsets.get(row.strategy, (4, 4)),
            textcoords="offset points",
            fontsize=8,
        )
    axis.axhline(0, color="#666666", linewidth=0.8)
    axis.set_title("Net CAGR versus annualized volatility")
    axis.set_xlabel("Annualized volatility")
    axis.set_ylabel("CAGR")
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def write_research_report(
    path: str | Path,
    *,
    metrics_oos: pd.DataFrame,
    metrics_frozen_test: pd.DataFrame,
    ml_metrics: dict[str, dict[str, object]],
    quality: dict[str, object],
    observed_start: str,
    observed_end: str,
    frozen_test_start: str,
    source_metadata_path: Path,
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ranked = metrics_frozen_test.sort_values("sharpe", ascending=False)
    best = ranked.iloc[0]
    ml_row = metrics_frozen_test.loc[
        metrics_frozen_test["strategy"] == "ml_meta"
    ].iloc[0]
    benchmark = metrics_frozen_test.loc[
        metrics_frozen_test["strategy"] == "benchmark_kodex200"
    ].iloc[0]
    frozen = ml_metrics["frozen_test"]
    baseline_frozen = ml_metrics["baseline_frozen_test"]
    ml_clears_gate = (
        frozen.get("roc_auc") is not None
        and float(frozen["roc_auc"]) >= 0.55
        and frozen.get("mean_daily_rank_ic") is not None
        and float(frozen["mean_daily_rank_ic"]) >= 0.02
        and float(ml_row["sharpe"])
        > float(
            metrics_frozen_test.loc[
                metrics_frozen_test["strategy"] == "rule_ensemble",
                "sharpe",
            ].iloc[0]
        )
    )
    quantitative_status = "PASS" if ml_clears_gate else "FAIL"
    promotion_status = "REJECT — research only"

    table_columns = [
        "strategy",
        "cagr",
        "sharpe",
        "max_drawdown",
        "annual_turnover",
        "total_cost_fraction",
    ]
    table = ranked[table_columns].copy()
    for column in ("cagr", "max_drawdown", "total_cost_fraction"):
        table[column] = table[column].map(lambda value: f"{value:.2%}")
    for column in ("sharpe", "annual_turnover"):
        table[column] = table[column].map(lambda value: f"{value:.2f}")

    report = f"""# 한국 주식 10전략 + ML 메타 필터: 5년 연구 결과

## tl;dr

- 입력 데이터 범위는 **{observed_start} ~ {observed_end}**, 고정 역사 평가 신호
  경계는 **{frozen_test_start}**이고 성과 수익률 표본은 **{best['start']}**부터다.
- 고정 평가 구간 위험조정 성과 1위는 `{best['strategy']}`로 Sharpe
  **{best['sharpe']:.2f}**, CAGR **{best['cagr']:.2%}**, 최대낙폭
  **{best['max_drawdown']:.2%}**였다.
- ML 메타 필터는 고정 평가 구간에서 Sharpe **{ml_row['sharpe']:.2f}**,
  CAGR **{ml_row['cagr']:.2%}**였다. 같은 기간 KODEX 200 비용 반영 기준은
  Sharpe **{benchmark['sharpe']:.2f}**, CAGR **{benchmark['cagr']:.2%}**다.
- 분류 자체의 고정 평가 ROC-AUC는
  **{frozen.get('roc_auc') if frozen.get('roc_auc') is not None else 'N/A'}**,
  주간 결정일 평균 Rank IC는
  **{frozen.get('mean_daily_rank_ic')
     if frozen.get('mean_daily_rank_ic') is not None else 'N/A'}**다.
  이것은 수익 보장이 아니라 종가 시점 후보 필터의 표본 밖 진단값이다.
- **정량 게이트: `{quantitative_status}` / 최종 ML 승격: `{promotion_status}`.**
  정량 기준은 ROC-AUC ≥ 0.55, 평균 Rank IC ≥ 0.02, 규칙 앙상블보다 높은
  net Sharpe다. 이 구간은 구현 감사 중 이미 반복 확인했으므로 새로운 미관측
  shadow 구간 없이는 승격하지 않는다. Logistic 기준선 ROC-AUC는
  **{baseline_frozen.get('roc_auc')
     if baseline_frozen.get('roc_auc') is not None else 'N/A'}**다.

## Context & Methods

### Key Assumptions

- KOSPI/KOSDAQ 현금주식 롱온리, 신용·공매도·레버리지 없음.
- `t`일 종가 정보로 신호를 만들고 가장 빠른 체결은 `t+1` 시가.
- 수수료·슬리피지는 양방향, 증권거래세는 매도에만 유효일자별 적용.
- 일평균 거래대금의 1%까지만 체결 가능한 것으로 제한.
- 전일 종가 대비 상·하한가 부근에서 시작하면 불리한 방향 시가 체결을 보수적으로 차단.
- Yahoo 수정 OHLCV는 연구용 편의 데이터이며 공식 KRX point-in-time master가 아니다.

## Data

- 행: {quality['row_count']:,}
- 종목: {quality['ticker_count']}
- 데이터 품질 상태: `{quality['status']}`
- 품질 이슈 수: {len(quality['issues'])}
- 원본 메타데이터: `{source_metadata_path}`

현재 생존 종목으로 구성한 고정 유니버스라 상장폐지 종목이 빠지는 생존편향이 남는다.
따라서 이 결과는 실주문 승격 기준이 아니라 연구/모의투자 기준선이다.

## Results

### 고정 역사 평가 구간 성과

{table.to_markdown(index=False)}

![Equity curves](equity_curves.png)

![Risk return](risk_return.png)

### ML 검증

```json
{json.dumps(_json_safe(ml_metrics), ensure_ascii=False, indent=2)}
```

## Takeaways

1. 최고 백테스트 하나를 곧바로 채택하지 않는다. 10개 전략을 동시에 본 선택편향이 있다.
2. ML은 규칙 전략 후보를 필터/상대 재가중할 뿐 새 주문을 만들거나 위험 한도를 우회하지 않는다.
   현재 모델은 승격 기준을 통과하지 못했으므로 paper 주문에서도 기본 비활성화한다.
3. 다음 단계는 공식 KRX point-in-time 유니버스와 상장폐지·거래정지·기업행사 데이터로
   재실행한 뒤 최소 60거래일 shadow/paper 관찰이다.
4. 이 평가 구간은 구현 감사 중 이미 확인됐으므로 인식론적으로 미관측인 최종
   홀드아웃이 아니다. 다음 승격 판단은 이후 새 shadow 데이터로만 한다.
"""
    output.write_text(report, encoding="utf-8")


def write_summary_json(path: str | Path, payload: dict[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
