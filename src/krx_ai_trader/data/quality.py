from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

Severity = Literal["critical", "high", "medium", "low"]


@dataclass(frozen=True)
class QualityIssue:
    severity: Severity
    check: str
    evidence: str
    ticker: str | None = None


@dataclass
class DataQualityReport:
    row_count: int
    ticker_count: int
    observed_start: str
    observed_end: str
    duplicate_keys: int
    null_rates: dict[str, float]
    per_ticker_rows: dict[str, int]
    issues: list[QualityIssue] = field(default_factory=list)

    @property
    def blocking(self) -> bool:
        return any(issue.severity in {"critical", "high"} for issue in self.issues)

    @property
    def status(self) -> str:
        if self.blocking:
            return "needs_revision"
        if self.issues:
            return "share_with_caveats"
        return "ready"

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["blocking"] = self.blocking
        payload["status"] = self.status
        return payload

    def write_json(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def validate_bars(
    bars: pd.DataFrame,
    expected_tickers: list[str] | None = None,
    *,
    min_rows_per_ticker: int = 500,
    excluded_sessions: list[str] | None = None,
) -> DataQualityReport:
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"Bars are missing required columns: {sorted(missing)}")
    if list(bars.index.names) != ["date", "ticker"]:
        raise ValueError("Bars must use a MultiIndex named ['date', 'ticker']")

    flat = bars.reset_index()
    flat["date"] = pd.to_datetime(flat["date"])
    duplicate_keys = int(flat.duplicated(["date", "ticker"]).sum())
    null_rates = {
        column: float(flat[column].isna().mean())
        for column in sorted(required.intersection(flat.columns))
    }
    per_ticker_rows = {
        str(ticker): int(count)
        for ticker, count in flat.groupby("ticker", observed=True).size().items()
    }
    report = DataQualityReport(
        row_count=int(len(flat)),
        ticker_count=int(flat["ticker"].nunique()),
        observed_start=flat["date"].min().date().isoformat(),
        observed_end=flat["date"].max().date().isoformat(),
        duplicate_keys=duplicate_keys,
        null_rates=null_rates,
        per_ticker_rows=per_ticker_rows,
    )
    if excluded_sessions:
        report.issues.append(
            QualityIssue(
                "medium",
                "source_wide_session_exclusion",
                f"Excluded {len(excluded_sessions)} sessions absent from every "
                f"primary-source security: {excluded_sessions[:5]}",
            )
        )

    if duplicate_keys:
        report.issues.append(
            QualityIssue(
                "critical",
                "unique_date_ticker",
                f"{duplicate_keys} duplicate (date, ticker) rows",
            )
        )

    audit_grade = flat.get("audit_grade")
    quarantined = flat.get("quarantined")
    leaked_quarantine = pd.Series(False, index=flat.index)
    if audit_grade is not None:
        leaked_quarantine |= ~audit_grade.fillna("Q").isin({"A", "B"})
    if quarantined is not None:
        leaked_quarantine |= quarantined.fillna(True).astype(bool)
    leaked_count = int(leaked_quarantine.sum())
    if leaked_count:
        report.issues.append(
            QualityIssue(
                "critical",
                "strict_source_quarantine",
                f"{leaked_count} quarantined or non-A/B source-audit rows leaked into strict bars",
            )
        )
    if expected_tickers:
        absent = sorted(set(expected_tickers).difference(per_ticker_rows))
        if absent:
            report.issues.append(
                QualityIssue("critical", "universe_coverage", f"Missing tickers: {absent}")
            )
        reference_threshold = max(1, int(np.ceil(len(expected_tickers) * 0.8)))
        session_counts = flat.groupby("date", observed=True)["ticker"].nunique()
        reference_dates = pd.DatetimeIndex(
            session_counts.loc[session_counts >= reference_threshold].index
        )
        for ticker in sorted(set(expected_tickers).intersection(per_ticker_rows)):
            ticker_dates = pd.DatetimeIndex(
                flat.loc[flat["ticker"] == ticker, "date"].drop_duplicates()
            )
            if ticker_dates.empty:
                continue
            internal_sessions = reference_dates[
                (reference_dates >= ticker_dates.min()) & (reference_dates <= ticker_dates.max())
            ]
            missing_sessions = internal_sessions.difference(ticker_dates)
            if len(missing_sessions):
                sample = [value.date().isoformat() for value in missing_sessions[:5]]
                report.issues.append(
                    QualityIssue(
                        "high",
                        "internal_session_completeness",
                        f"Missing {len(missing_sessions)} broad-market sessions; "
                        f"first dates: {sample}",
                        ticker,
                    )
                )
    for ticker, count in per_ticker_rows.items():
        if count < min_rows_per_ticker:
            report.issues.append(
                QualityIssue(
                    "high",
                    "history_length",
                    f"Only {count} daily rows; minimum is {min_rows_per_ticker}",
                    ticker,
                )
            )

    invalid_price = (
        (flat[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (flat["high"] < flat[["open", "close"]].max(axis=1))
        | (flat["low"] > flat[["open", "close"]].min(axis=1))
        | (flat["high"] < flat["low"])
    )
    invalid_count = int(invalid_price.sum())
    if invalid_count:
        report.issues.append(
            QualityIssue(
                "critical",
                "ohlc_invariants",
                f"{invalid_count} rows violate positive-price or OHLC ordering rules",
            )
        )
    negative_volume = int((flat["volume"].fillna(0) < 0).sum())
    if negative_volume:
        report.issues.append(
            QualityIssue("critical", "non_negative_volume", f"{negative_volume} negative volumes")
        )

    zero_flat = (
        flat["volume"].eq(0)
        & flat["open"].eq(flat["high"])
        & flat["high"].eq(flat["low"])
        & flat["low"].eq(flat["close"])
    )
    if zero_flat.any():
        per_date_fraction = zero_flat.groupby(flat["date"]).mean()
        broad_dates = per_date_fraction.loc[per_date_fraction >= 0.80]
        if len(broad_dates):
            sample = [value.date().isoformat() for value in broad_dates.index[:5]]
            report.issues.append(
                QualityIssue(
                    "high",
                    "broad_zero_volume_flat_placeholder",
                    f"{len(broad_dates)} sessions have zero-volume flat bars "
                    f"for at least 80% of rows; first dates: {sample}",
                )
            )
        report.issues.append(
            QualityIssue(
                "medium",
                "zero_volume_flat_rows",
                f"{int(zero_flat.sum())} zero-volume O=H=L=C rows remain",
            )
        )

    raw_fields = {"raw_open", "raw_high", "raw_low", "raw_close"}
    present_raw_fields = raw_fields.intersection(flat.columns)
    if present_raw_fields and present_raw_fields != raw_fields:
        report.issues.append(
            QualityIssue(
                "critical",
                "raw_ohlc_schema",
                f"Partial raw OHLC schema: {sorted(present_raw_fields)}",
            )
        )
    elif present_raw_fields == raw_fields:
        raw_invalid = (
            flat[list(raw_fields)].isna().any(axis=1)
            | (flat[list(raw_fields)] <= 0).any(axis=1)
            | (flat["raw_high"] < flat[["raw_open", "raw_close"]].max(axis=1))
            | (flat["raw_low"] > flat[["raw_open", "raw_close"]].min(axis=1))
            | (flat["raw_high"] < flat["raw_low"])
        )
        raw_invalid_count = int(raw_invalid.sum())
        if raw_invalid_count:
            report.issues.append(
                QualityIssue(
                    "critical",
                    "raw_ohlc_invariants",
                    f"{raw_invalid_count} rows violate raw OHLC completeness or ordering rules",
                )
            )

    for column, null_rate in null_rates.items():
        if null_rate > 0:
            severity: Severity = "high" if column in {"open", "high", "low", "close"} else "medium"
            report.issues.append(
                QualityIssue(
                    severity,
                    "required_field_completeness",
                    f"{column} null rate is {null_rate:.3%}",
                )
            )

    unique_flat = flat.drop_duplicates(["date", "ticker"], keep="last")
    close = unique_flat.pivot(index="date", columns="ticker", values="close").sort_index()
    daily_returns = close.pct_change(fill_method=None)
    extreme = daily_returns.abs() > 0.35
    for ticker in extreme.columns:
        count = int(extreme[ticker].sum())
        if count:
            dates = [value.date().isoformat() for value in extreme.index[extreme[ticker]][:3]]
            report.issues.append(
                QualityIssue(
                    "medium",
                    "adjusted_return_outlier",
                    f"{count} adjusted daily moves >35%; first dates: {dates}",
                    str(ticker),
                )
            )

    adjustment = flat.get("adjustment_factor")
    if adjustment is not None:
        invalid_adjustment_mask = ~np.isfinite(adjustment.to_numpy(dtype=float)) | (
            adjustment.to_numpy(dtype=float) <= 0
        )
        repaired_mask = flat.get(
            "repaired_from_naver",
            pd.Series(False, index=flat.index),
        ).fillna(False)
        unresolved_repaired = invalid_adjustment_mask & repaired_mask.to_numpy(dtype=bool)
        invalid_adjustment = int((invalid_adjustment_mask & ~unresolved_repaired).sum())
        if invalid_adjustment:
            report.issues.append(
                QualityIssue(
                    "high",
                    "adjustment_factor_validity",
                    f"{invalid_adjustment} invalid adjustment factors",
                )
            )
        unresolved_count = int(unresolved_repaired.sum())
        if unresolved_count:
            report.issues.append(
                QualityIssue(
                    "medium",
                    "unresolved_raw_value",
                    f"{unresolved_count} repaired rows cross a corporate-action "
                    "factor boundary; adjusted OHLC is retained but raw_close/ADV "
                    "is left unavailable",
                )
            )

    repaired = flat.get("repaired_from_naver")
    if repaired is not None and repaired.fillna(False).any():
        repaired_rows = flat.loc[repaired.fillna(False), ["date", "ticker"]]
        sample = [
            f"{row.ticker}:{row.date.date().isoformat()}"
            for row in repaired_rows.head(5).itertuples(index=False)
        ]
        report.issues.append(
            QualityIssue(
                "medium",
                "secondary_source_repair",
                f"{len(repaired_rows)} invalid or missing Yahoo rows replaced from Naver; "
                f"sample: {sample}",
            )
        )

    # A long gap can be a suspension or missing ingestion. It is not automatically fatal.
    for ticker, group in flat.groupby("ticker", observed=True):
        max_gap = int(group["date"].sort_values().diff().dt.days.max())
        if max_gap > 10:
            report.issues.append(
                QualityIssue(
                    "medium",
                    "calendar_gap",
                    f"Maximum gap between observations is {max_gap} calendar days",
                    str(ticker),
                )
            )
    return report
