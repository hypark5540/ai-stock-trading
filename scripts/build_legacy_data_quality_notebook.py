from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "artifacts/legacy_turtle"
STRICT = ROOT / "artifacts/legacy_turtle_strict"
OUTPUT = ROOT / "notebooks/03_legacy_data_quality_audit.ipynb"


def _score(
    frame: pd.DataFrame,
    window: str,
    strategy: str,
) -> pd.Series:
    rows = frame.loc[
        frame["window"].eq(window) & frame["strategy"].eq(strategy)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {window}/{strategy}")
    return rows.iloc[0]


def main() -> None:
    old_scorecard = pd.read_csv(OLD / "scorecard.csv")
    strict_scorecard = pd.read_csv(STRICT / "scorecard.csv")
    summary = json.loads(
        (STRICT / "summary.json").read_text(encoding="utf-8")
    )
    audit_stats = summary["data"]["source_audit"]
    old_five = _score(old_scorecard, "5y_fresh", "legacy_fixed_30")
    strict_five = _score(strict_scorecard, "5y_fresh", "legacy_fixed_30")
    old_one = _score(old_scorecard, "1y_fresh", "legacy_fixed_30")
    strict_one = _score(strict_scorecard, "1y_fresh", "legacy_fixed_30")
    raw_five = _score(
        strict_scorecard,
        "5y_fresh_kis_raw",
        "legacy_fixed_30_kis_raw",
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
            "# Legacy Turtle 시장데이터 보강 감사"
        ),
        nbf.v4.new_markdown_cell(
            f"""## tl;dr

- Yahoo와 Naver의 **전 종목·전 기간 일봉**을 날짜별로 교차검증했다.
- strict 입력에는 A/B 등급 **{audit_stats['strict_row_count']:,}행**만 남기고,
  판단 불가 또는 가격 불일치 **{audit_stats['quarantined_rows']:,}행**은 격리했다.
- Yahoo 0거래량 보합 placeholder는
  **{audit_stats['yahoo_zero_flat_rows']:,}행** 검출했다.
- 자동 품질판정은 **{summary['data']['quality_status']}**, 연구 결과 공유
  판정은 **{summary['data']['analysis_disposition']}**다.
- 의도 규칙 30종목의 5년 총수익은 정제 전
  **{old_five['total_return']:.2%}**에서 strict
  **{strict_five['total_return']:.2%}**로 바뀌었다.
  최근 1년은 **{old_one['total_return']:.2%} → {strict_one['total_return']:.2%}**다.
- 원본 KIS가 요청한 원주가 가격축 민감도는 5년
  **{raw_five['total_return']:.2%}**다. 기업행사 수량·현금배당 원장이
  없으므로 이 값은 경제적 총수익이 아니라 보조 결과다.
"""
        ),
        nbf.v4.new_markdown_cell(
            """## Context & Methods

기존 백테스트는 Yahoo 수정 OHLCV의 구조적 결측만 Naver로 보완했다.
이번 감사에서는 두 소스를 모든 날짜에 동시에 조회하고, 현재 행이나 미래 행을
자기 정규화에 쓰지 않는 causal 규칙을 적용했다.

### Key Assumptions

- `A`: 과거 동일 구간 중첩값으로 정규화한 두 소스 가격이 허용범위 내 일치
- `B`: 구조적으로 정상인 단일소스·warmup·causal repair·거래량 보완
- `Q`: 두 정상 가격의 중대 불일치, 정규화 부족, 또는 비거래 placeholder
- strict bars에는 `A+B`만 들어가고 `Q`는 종목별 결측으로 남는다.
- 수정 OHLC는 총수익 가격 근사, raw OHLC는 원본 KIS 원주가 가격축 민감도에 사용한다.
"""
        ),
        nbf.v4.new_code_cell(
            """import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "artifacts/legacy_turtle_strict").exists():
    ROOT = ROOT.parent
OLD = ROOT / "artifacts/legacy_turtle"
STRICT = ROOT / "artifacts/legacy_turtle_strict"

old_scorecard = pd.read_csv(OLD / "scorecard.csv")
strict_scorecard = pd.read_csv(STRICT / "scorecard.csv")
summary = json.loads((STRICT / "summary.json").read_text(encoding="utf-8"))
quality = json.loads((STRICT / "data_quality.json").read_text(encoding="utf-8"))
metadata_path = ROOT / summary["data"]["metadata_path"]
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
audit = pd.read_parquet(ROOT / summary["data"]["source_audit_path"])
strict_daily = pd.read_parquet(STRICT / "daily_equity.parquet")
strict_trades = pd.read_parquet(STRICT / "trades.parquet")
"""
        ),
        nbf.v4.new_markdown_cell("## Data"),
        nbf.v4.new_code_cell(
            """pd.DataFrame({
    "value": {
        "audit rows": len(audit),
        "strict rows": quality["row_count"],
        "tickers": quality["ticker_count"],
        "observed start": quality["observed_start"],
        "observed end": quality["observed_end"],
        "automated quality status": summary["data"]["quality_status"],
        "analysis disposition": summary["data"]["analysis_disposition"],
        "content-addressed raw snapshots": len(metadata["raw_snapshots"]),
        "causal Naver price repairs": summary["data"]["source_audit"][
            "causal_naver_repair_rows"
        ],
        "Naver volume repairs": summary["data"]["source_audit"][
            "selected_source_counts"
        ].get("hybrid_yahoo_price_naver_volume", 0),
    }
})"""
        ),
        nbf.v4.new_code_cell(
            """grade_counts = (
    audit["audit_grade"].value_counts()
    .rename_axis("audit_grade")
    .reset_index(name="rows")
)
flag_counts = (
    audit.assign(flag=audit["audit_flags"].str.split("|"))
    .explode("flag")
    .query("flag != ''")
    .groupby("flag", as_index=False)
    .size()
    .sort_values("size", ascending=False)
)
display(grade_counts)
display(flag_counts.head(15))"""
        ),
        nbf.v4.new_markdown_cell("## Results"),
        nbf.v4.new_code_cell(
            """fig, ax = plt.subplots(figsize=(7, 4))
ordered = grade_counts.set_index("audit_grade").reindex(["A", "B", "Q"]).fillna(0)
ax.bar(ordered.index, ordered["rows"], color=["#2456A6", "#D08A00", "#777777"])
ax.set_title("Cross-source audit rows by grade")
ax.set_ylabel("Date × ticker rows")
ax.grid(axis="y", alpha=0.2)
for index, value in enumerate(ordered["rows"]):
    ax.text(index, value, f"{int(value):,}", ha="center", va="bottom")
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_code_cell(
            """comparison_keys = [
    ("5y_fresh", "legacy_fixed_30"),
    ("1y_fresh", "legacy_fixed_30"),
    ("5y_fresh", "benchmark_kodex200"),
    ("1y_fresh", "benchmark_kodex200"),
]
comparison_rows = []
for window, strategy in comparison_keys:
    for version, frame in [("before", old_scorecard), ("strict", strict_scorecard)]:
        row = frame.loc[
            frame["window"].eq(window) & frame["strategy"].eq(strategy)
        ].iloc[0]
        comparison_rows.append({
            "window": window,
            "strategy": strategy,
            "dataset": version,
            "total_return": row["total_return"],
            "sharpe": row["sharpe"],
            "max_drawdown": row["max_drawdown"],
        })
comparison = pd.DataFrame(comparison_rows)
comparison"""
        ),
        nbf.v4.new_code_cell(
            """plot = comparison.pivot(
    index=["window", "strategy"],
    columns="dataset",
    values="total_return",
)
plot.plot.bar(figsize=(11, 5), color=["#A9ADB2", "#2456A6"])
plt.title("Total return before and after strict data audit")
plt.ylabel("Total return")
plt.gca().yaxis.set_major_formatter(
    plt.FuncFormatter(lambda value, _: f"{value:.0%}")
)
plt.axhline(0, color="#333333", linewidth=0.8)
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_code_cell(
            """monthly_audit = (
    audit.assign(
        month=pd.to_datetime(audit["date"]).dt.to_period("M").dt.to_timestamp(),
        repaired=audit["selected_source"].eq("naver"),
        volume_repaired=audit["selected_source"].eq(
            "hybrid_yahoo_price_naver_volume"
        ),
    )
    .groupby("month", as_index=False)
    .agg(
        quarantined=("quarantined", "sum"),
        price_repaired=("repaired", "sum"),
        volume_repaired=("volume_repaired", "sum"),
    )
)
monthly_audit.set_index("month").plot(
    figsize=(12, 5),
    color=["#777777", "#2456A6", "#D08A00"],
)
plt.title("Monthly cross-source audit interventions")
plt.ylabel("Date × ticker rows")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell("## Reconciliation Checks"),
        nbf.v4.new_code_cell(
            """assert not strict_daily.empty
assert set(audit.loc[audit["quarantined"], "audit_grade"]) == {"Q"}
assert audit["quarantined"].eq(audit["audit_grade"].eq("Q")).all()
reference_dates = pd.to_datetime(
    audit["normalization_reference_date"], errors="coerce"
)
audit_dates = pd.to_datetime(audit["date"])
has_reference = reference_dates.notna()
assert (reference_dates.loc[has_reference] < audit_dates.loc[has_reference]).all()

q_keys = set(zip(
    pd.to_datetime(audit.loc[audit["quarantined"], "date"]),
    audit.loc[audit["quarantined"], "ticker"].astype(str),
    strict=True,
))
trade_keys = set(zip(
    pd.to_datetime(strict_trades["date"]),
    strict_trades["ticker"].astype(str),
    strict=True,
))
assert q_keys.isdisjoint(trade_keys)

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

digest_records = [
    *(dict(kind=kind, **record) for kind, record in metadata["artifacts"].items()),
    *(dict(kind=f"raw:{record['provider']}", **record)
      for record in metadata["raw_snapshots"]),
]
digest_checks = []
for record in digest_records:
    relative_path = Path(record["relative_path"])
    assert not relative_path.is_absolute() and ".." not in relative_path.parts
    artifact_path = metadata_path.parent / relative_path
    observed_sha256 = sha256_file(artifact_path)
    assert observed_sha256 == record["sha256"]
    digest_checks.append({
        "kind": record["kind"],
        "path": relative_path.as_posix(),
        "sha256": observed_sha256,
        "size_bytes": artifact_path.stat().st_size,
    })

fresh = strict_scorecard[strict_scorecard["window"].isin([
    "5y_fresh", "1y_fresh", "5y_fresh_kis_raw", "1y_fresh_kis_raw"
])]
terminal = (
    strict_daily.sort_values("date")
    .groupby(["window", "strategy"], as_index=False)
    .tail(1)[["window", "strategy", "equity"]]
)
check = fresh.merge(terminal, on=["window", "strategy"])
assert np.allclose(check["final_equity_krw"], check["equity"], atol=1e-6)
display(check[["window", "strategy", "final_equity_krw", "equity"]])
pd.DataFrame(digest_checks).groupby("kind", as_index=False).agg(
    files=("path", "count"),
    bytes=("size_bytes", "sum"),
)"""
        ),
        nbf.v4.new_markdown_cell(
            """## Takeaways

1. 정제 전 성적은 일부 Yahoo 소스 장애를 거래 가능한 보합봉처럼 처리했으므로
   잠정치로만 남기고, strict 결과를 새 기준선으로 사용한다.
2. 최근 1년에는 대규모 zero-flat 군집이 없어 변화가 작을 가능성이 높지만,
   5년 값은 2022~2023년 데이터 장애 보정에 더 민감하다.
3. `fid_org_adj_prc=1`의 원주가 민감도는 원본 코드의 가격축을 보여주지만,
   배당·분할·합병 원장 없는 경제적 P&L로 홍보하면 안 된다.
4. KRX 공식 키를 발급받으면 같은 노트북에서 strict fallback과 공식 원주가를
   날짜×종목 단위로 다시 대사하는 것이 다음 단계다.
"""
        ),
        nbf.v4.new_markdown_cell(
            """## Caveats

- Yahoo와 Naver가 동시에 같은 오류를 가진 행은 이 교차검증으로 탐지할 수 없다.
- 현재 생존 30종목 고정 유니버스라 상장폐지·과거 구성종목 편향은 남는다.
- 일봉으로 장중 돌파와 손절의 정확한 순서를 복원할 수 없다.
- KRX/OpenDART/공공데이터 인증키가 없어 공식 원시가격·기업행사 전수 대사는 미완료다.
"""
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
