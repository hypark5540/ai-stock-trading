from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/latest"
OUTPUT = ROOT / "notebooks/01_five_year_research.ipynb"


def main() -> None:
    summary = json.loads((ARTIFACTS / "summary.json").read_text(encoding="utf-8"))
    frozen_test = pd.DataFrame(summary["metrics_frozen_test"]).set_index("strategy")
    ml_metrics = summary["ml_metrics"]["frozen_test"]
    best = frozen_test.sort_values("sharpe", ascending=False).iloc[0]
    best_name = frozen_test.sort_values("sharpe", ascending=False).index[0]
    ml_row = frozen_test.loc["ml_meta"]
    promotion = summary["ml_promotion"]["status"]
    data = summary["data"]

    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3.11+"}
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Five-Year Korean Equity Strategy & ML Walk-Forward Review"
        ),
        nbf.v4.new_markdown_cell(
            f"""## tl;dr

- Data: **{data['observed_start']} through {data['observed_end']}**, 25 equities plus
  KODEX 200; quality status **{data['quality_status']}**.
- Best frozen-test net Sharpe: **{best_name} {best['sharpe']:.2f}** with CAGR
  **{best['cagr']:.2%}** and max drawdown **{best['max_drawdown']:.2%}**.
- ML meta filter/reweighter: net Sharpe **{ml_row['sharpe']:.2f}**, ROC-AUC
  **{ml_metrics['roc_auc']:.3f}**, mean weekly-decision Rank IC
  **{ml_metrics['mean_daily_rank_ic']:.3f}**.
- Promotion decision: **{promotion}**. The model stays research-only when it does not
  clear both quantitative gates and a new untouched shadow-data gate.
"""
        ),
        nbf.v4.new_markdown_cell(
            """## Context & Methods

The notebook is a reader-facing companion to `krx-ai-trader research`. Signals use
information through close *t* and can first trade at open *t+1*. Costs include
date-effective Korean sell taxes, two-sided commission/slippage, and a 1% ADV
participation ceiling.

### Key Assumptions

- Cash equities, long-only, no margin or shorting.
- Yahoo adjusted OHLCV is a research convenience source; invalid or missing rows are
  repaired from Naver and recorded in data quality evidence.
- The 25-name current universe has survivorship bias.
- ML uses date-blocked rolling training, label purge, embargo, and a last-252-session
  frozen historical test. It may filter and relatively reweight rule candidates but
  cannot originate a position.
"""
        ),
        nbf.v4.new_code_cell(
            """import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "artifacts/latest").exists():
    ROOT = ROOT.parent
ARTIFACTS = ROOT / "artifacts/latest"
summary = json.loads((ARTIFACTS / "summary.json").read_text(encoding="utf-8"))
quality = json.loads((ARTIFACTS / "data_quality.json").read_text(encoding="utf-8"))
metrics_oos = pd.read_csv(ARTIFACTS / "strategy_metrics_all_oos.csv")
metrics_frozen = pd.read_csv(ARTIFACTS / "strategy_metrics_frozen_test.csv")
predictions = pd.read_parquet(ARTIFACTS / "ml_oos_predictions.parquet")
equity = pd.read_parquet(ARTIFACTS / "equity_curves_frozen_test.parquet")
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
        "quality_status": quality["status"],
        "quality_issues": len(quality["issues"]),
    }
})"""
        ),
        nbf.v4.new_code_cell(
            """pd.DataFrame(quality["issues"])[["severity", "check", "evidence"]]"""
        ),
        nbf.v4.new_markdown_cell("## Results"),
        nbf.v4.new_code_cell(
            """columns = [
    "strategy", "cagr", "sharpe", "max_drawdown",
    "annual_turnover", "total_cost_fraction"
]
metrics_frozen[columns].sort_values("sharpe", ascending=False).reset_index(drop=True)"""
        ),
        nbf.v4.new_code_cell(
            """normalized = equity / equity.iloc[0] * 100
ax = normalized.plot(figsize=(14, 8), alpha=0.72)
ax.set_title("Frozen historical-test net equity curves")
ax.set_ylabel("Equity index (start = 100)")
ax.grid(alpha=0.2)
plt.show()"""
        ),
        nbf.v4.new_code_cell(
            """ml_comparison = pd.DataFrame({
    "gradient_boosting": summary["ml_metrics"]["frozen_test"],
    "logistic_baseline": summary["ml_metrics"]["baseline_frozen_test"],
})
ml_comparison"""
        ),
        nbf.v4.new_code_cell(
            """summary["ml_promotion"]"""
        ),
        nbf.v4.new_markdown_cell(
            f"""## Takeaways

1. `{best_name}` ranks first in this specific historical test, but the unusually strong
   2025–2026 Korean market and simultaneous comparison of ten strategies make direct
   promotion unsafe.
2. The ML model's frozen-test AUC **{ml_metrics['roc_auc']:.3f}** and Rank IC
   **{ml_metrics['mean_daily_rank_ic']:.3f}** do not demonstrate a stable edge.
3. The next valid evidence step is official KRX point-in-time data including delistings,
   followed by at least 60 trading sessions of shadow/paper observation.
4. This historical test was inspected during implementation audit; only new shadow
   data can provide an untouched promotion gate.
"""
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
