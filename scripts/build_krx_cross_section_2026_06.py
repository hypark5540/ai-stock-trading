from __future__ import annotations

import json
import math
import re
import threading
import xml.etree.ElementTree as element_tree
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "artifacts" / "krx_outlook_2026_06"
AS_OF = date(2026, 6, 30)
HISTORY_START = date(2021, 6, 1)
DETAIL_LIMIT = 500
MAX_WORKERS = 8

NAVER_MARKET_URL = "https://m.stock.naver.com/api/stocks/marketValue"
NAVER_CHART_URL = "https://fchart.stock.naver.com/sise.nhn"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"

EXCLUDED_NAME_PARTS = ("스팩", "리츠")
PREFERRED_NAME = re.compile(r"(?:우|우B|우C|우선주)$")
THREAD_LOCAL = threading.local()


@dataclass(frozen=True)
class PriceFetch:
    ticker: str
    frame: pd.DataFrame | None
    error: str | None


def _session() -> requests.Session:
    existing = getattr(THREAD_LOCAL, "session", None)
    if existing is not None:
        return existing
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": "krx-ai-trader/0.1 research"})
    THREAD_LOCAL.session = session
    return session


def _epoch(day: date) -> int:
    return int(datetime.combine(day, time.min, tzinfo=UTC).timestamp())


def _number(value: object) -> float:
    if value is None:
        return float("nan")
    text = str(value).replace(",", "").strip()
    if text in {"", "N/A", "nan", "None"}:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _is_common_stock(row: dict[str, Any]) -> bool:
    name = str(row.get("stockName", ""))
    return (
        row.get("stockEndType") == "stock"
        and not any(part in name for part in EXCLUDED_NAME_PARTS)
        and PREFERRED_NAME.search(name) is None
    )


def fetch_naver_universe() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    raw_pages: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for market in ("KOSPI", "KOSDAQ"):
        for page in range(1, 50):
            response = _session().get(
                f"{NAVER_MARKET_URL}/{market}",
                params={"page": page, "pageSize": 100},
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            stocks = payload.get("stocks") or []
            raw_pages.append(
                {
                    "market": market,
                    "page": page,
                    "payload": payload,
                }
            )
            for stock in stocks:
                records.append(
                    {
                        "ticker": str(stock.get("itemCode", "")),
                        "name": str(stock.get("stockName", "")),
                        "market": market,
                        "stock_end_type": stock.get("stockEndType"),
                        "current_close": _number(stock.get("closePriceRaw")),
                        "current_market_cap_krw": _number(
                            stock.get("marketValueRaw")
                        ),
                        "current_trading_value_krw": _number(
                            stock.get("accumulatedTradingValueRaw")
                        ),
                        "snapshot_at": stock.get("localTradedAt"),
                        "common_stock": _is_common_stock(stock),
                    }
                )
            if len(stocks) < 100:
                break
    universe = (
        pd.DataFrame(records)
        .drop_duplicates("ticker")
        .sort_values("current_market_cap_krw", ascending=False)
        .reset_index(drop=True)
    )
    return universe, raw_pages


def fetch_naver_prices(ticker: str) -> PriceFetch:
    try:
        response = _session().get(
            NAVER_CHART_URL,
            params={
                "symbol": ticker,
                "timeframe": "day",
                "count": 1400,
                "requestType": "0",
            },
            timeout=30,
        )
        response.raise_for_status()
        document = element_tree.fromstring(response.content.decode("euc-kr"))
        records: list[dict[str, object]] = []
        for item in document.findall(".//item"):
            values = str(item.attrib.get("data", "")).split("|")
            if len(values) < 6:
                continue
            records.append(
                {
                    "date": pd.to_datetime(values[0], format="%Y%m%d"),
                    "open": _number(values[1]),
                    "high": _number(values[2]),
                    "low": _number(values[3]),
                    "close": _number(values[4]),
                    "volume": _number(values[5]),
                }
            )
        frame = pd.DataFrame(records)
        if frame.empty:
            raise ValueError("empty Naver fchart response")
        frame = (
            frame.loc[
                frame["date"].between(
                    pd.Timestamp(HISTORY_START),
                    pd.Timestamp(AS_OF),
                )
            ]
            .sort_values("date")
            .drop_duplicates("date")
            .reset_index(drop=True)
        )
        return PriceFetch(ticker=ticker, frame=frame, error=None)
    except Exception as exc:  # noqa: BLE001 - preserve per-ticker fetch failures
        return PriceFetch(ticker=ticker, frame=None, error=str(exc))


def fetch_yahoo_prices(ticker: str, market: str) -> PriceFetch:
    symbol = f"{ticker}.{'KS' if market == 'KOSPI' else 'KQ'}"
    try:
        response = _session().get(
            f"{YAHOO_CHART_URL}/{symbol}",
            params={
                "period1": _epoch(HISTORY_START),
                "period2": _epoch(AS_OF + timedelta(days=1)),
                "interval": "1d",
                "events": "div,splits",
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        chart = payload.get("chart", {})
        if chart.get("error"):
            raise ValueError(str(chart["error"]))
        results = chart.get("result") or []
        if not results:
            raise ValueError("empty Yahoo chart response")
        result = results[0]
        timestamps = result.get("timestamp") or []
        quote = (result.get("indicators", {}).get("quote") or [{}])[0]
        adjusted_rows = result.get("indicators", {}).get("adjclose") or [{}]
        adjusted = adjusted_rows[0].get("adjclose") or quote.get("close") or []
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(timestamps, unit="s", utc=True)
                .tz_convert("Asia/Seoul")
                .tz_localize(None)
                .normalize(),
                "raw_close": quote.get("close"),
                "adjusted_close": adjusted,
                "volume": quote.get("volume"),
            }
        )
        frame = (
            frame.loc[
                frame["date"].between(
                    pd.Timestamp(HISTORY_START),
                    pd.Timestamp(AS_OF),
                )
            ]
            .sort_values("date")
            .drop_duplicates("date")
            .reset_index(drop=True)
        )
        return PriceFetch(ticker=ticker, frame=frame, error=None)
    except Exception as exc:  # noqa: BLE001 - preserve per-ticker fetch failures
        return PriceFetch(ticker=ticker, frame=None, error=str(exc))


def _anchor_value(
    frame: pd.DataFrame,
    column: str,
    anchor: date,
    *,
    max_staleness_days: int = 10,
) -> tuple[pd.Timestamp | None, float]:
    eligible = frame.loc[frame["date"].le(pd.Timestamp(anchor)), ["date", column]]
    eligible = eligible.dropna()
    if eligible.empty:
        return None, float("nan")
    row = eligible.iloc[-1]
    observed_date = pd.Timestamp(row["date"])
    if (pd.Timestamp(anchor) - observed_date).days > max_staleness_days:
        return observed_date, float("nan")
    return observed_date, float(row[column])


def _period_metrics(
    frame: pd.DataFrame,
    column: str,
    years: int,
) -> dict[str, float]:
    start = date(AS_OF.year - years, AS_OF.month, AS_OF.day)
    start_date, start_value = _anchor_value(frame, column, start)
    end_date, end_value = _anchor_value(frame, column, AS_OF)
    result = {
        f"return_{years}y": float("nan"),
        f"sharpe_{years}y": float("nan"),
        f"max_drawdown_{years}y": float("nan"),
        f"start_date_{years}y": (
            start_date.strftime("%Y-%m-%d") if start_date is not None else None
        ),
    }
    if (
        start_date is None
        or end_date is None
        or not math.isfinite(start_value)
        or not math.isfinite(end_value)
        or start_value <= 0
    ):
        return result
    period = frame.loc[
        frame["date"].between(start_date, end_date),
        ["date", column],
    ].dropna()
    daily = period[column].pct_change(fill_method=None).dropna()
    total_return = end_value / start_value - 1.0
    volatility = float(daily.std(ddof=0))
    sharpe = (
        float(daily.mean() / volatility * np.sqrt(252.0))
        if volatility > 0
        else float("nan")
    )
    wealth = period[column] / start_value
    drawdown = wealth / wealth.cummax() - 1.0
    result.update(
        {
            f"return_{years}y": total_return,
            f"sharpe_{years}y": sharpe,
            f"max_drawdown_{years}y": float(drawdown.min()),
        }
    )
    return result


def _price_summary(
    row: pd.Series,
    naver: PriceFetch,
    yahoo: PriceFetch,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "ticker": row["ticker"],
        "name": row["name"],
        "market": row["market"],
        "current_market_cap_krw": row["current_market_cap_krw"],
        "naver_error": naver.error,
        "yahoo_error": yahoo.error,
    }
    if naver.frame is not None and not naver.frame.empty:
        naver_frame = naver.frame
        naver_end_date, naver_end = _anchor_value(naver_frame, "close", AS_OF)
        raw_returns = naver_frame["close"].pct_change(fill_method=None)
        last_60 = naver_frame.tail(60)
        summary.update(
            {
                "naver_end_date": (
                    naver_end_date.strftime("%Y-%m-%d")
                    if naver_end_date is not None
                    else None
                ),
                "naver_raw_close": naver_end,
                "average_trading_value_60d_krw": float(
                    (last_60["close"] * last_60["volume"]).median()
                ),
                "raw_corporate_action_jump": bool(
                    (raw_returns.abs() > 0.50).fillna(False).any()
                ),
            }
        )
    if yahoo.frame is not None and not yahoo.frame.empty:
        yahoo_frame = yahoo.frame
        yahoo_end_date, yahoo_raw_end = _anchor_value(
            yahoo_frame,
            "raw_close",
            AS_OF,
        )
        _, yahoo_adjusted_end = _anchor_value(
            yahoo_frame,
            "adjusted_close",
            AS_OF,
        )
        summary.update(
            {
                "yahoo_end_date": (
                    yahoo_end_date.strftime("%Y-%m-%d")
                    if yahoo_end_date is not None
                    else None
                ),
                "yahoo_raw_close": yahoo_raw_end,
                "yahoo_adjusted_close": yahoo_adjusted_end,
            }
        )
        for years in (1, 3, 5):
            summary.update(
                _period_metrics(yahoo_frame, "adjusted_close", years)
            )
    naver_end = float(summary.get("naver_raw_close", float("nan")))
    yahoo_end = float(summary.get("yahoo_raw_close", float("nan")))
    if (
        math.isfinite(naver_end)
        and math.isfinite(yahoo_end)
        and naver_end > 0
    ):
        summary["end_close_disagreement_bps"] = (
            abs(yahoo_end / naver_end - 1.0) * 10_000.0
        )
    else:
        summary["end_close_disagreement_bps"] = float("nan")

    current_cap = float(row["current_market_cap_krw"])
    current_close = float(row["current_close"])
    if (
        math.isfinite(current_cap)
        and math.isfinite(current_close)
        and current_close > 0
        and math.isfinite(naver_end)
    ):
        summary["market_cap_2026_06_30_est_krw"] = (
            current_cap * naver_end / current_close
        )
    else:
        summary["market_cap_2026_06_30_est_krw"] = float("nan")

    disagreement = float(summary["end_close_disagreement_bps"])
    summary["quality_grade"] = (
        "A"
        if (
            naver.error is None
            and yahoo.error is None
            and math.isfinite(disagreement)
            and disagreement <= 50.0
            and summary.get("naver_end_date") == AS_OF.isoformat()
            and summary.get("yahoo_end_date") == AS_OF.isoformat()
        )
        else "Q"
    )
    return summary


def _percentile(series: pd.Series, *, ascending: bool = True) -> pd.Series:
    return series.rank(pct=True, ascending=ascending, na_option="bottom")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    universe, raw_pages = fetch_naver_universe()
    universe.to_csv(OUTPUT_DIR / "universe_snapshot.csv", index=False)
    (OUTPUT_DIR / "universe_raw_pages.json").write_text(
        json.dumps(raw_pages, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    common = universe.loc[universe["common_stock"]].copy()
    detail = common.nlargest(DETAIL_LIMIT, "current_market_cap_krw")
    rows_by_ticker = {
        str(row["ticker"]): row
        for _, row in detail.iterrows()
    }

    naver_results: dict[str, PriceFetch] = {}
    yahoo_results: dict[str, PriceFetch] = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        naver_futures = {
            pool.submit(fetch_naver_prices, ticker): ticker
            for ticker in rows_by_ticker
        }
        yahoo_futures = {
            pool.submit(
                fetch_yahoo_prices,
                ticker,
                str(row["market"]),
            ): ticker
            for ticker, row in rows_by_ticker.items()
        }
        for future in as_completed(naver_futures):
            result = future.result()
            naver_results[result.ticker] = result
        for future in as_completed(yahoo_futures):
            result = future.result()
            yahoo_results[result.ticker] = result

    summaries = [
        _price_summary(
            row,
            naver_results[ticker],
            yahoo_results[ticker],
        )
        for ticker, row in rows_by_ticker.items()
    ]
    screen = pd.DataFrame(summaries)
    eligible = screen.loc[
        screen["quality_grade"].eq("A")
        & screen["market_cap_2026_06_30_est_krw"].ge(500_000_000_000)
        & screen["average_trading_value_60d_krw"].ge(5_000_000_000)
        & screen["return_1y"].notna()
    ].copy()

    eligible["momentum_percentile"] = (
        0.50 * _percentile(eligible["return_1y"])
        + 0.20 * _percentile(eligible["return_3y"])
        + 0.20 * _percentile(eligible["sharpe_1y"])
        + 0.10 * _percentile(eligible["max_drawdown_1y"])
    )
    eligible["liquidity_percentile"] = _percentile(
        eligible["average_trading_value_60d_krw"]
    )
    eligible["quantitative_score"] = (
        90.0 * eligible["momentum_percentile"]
        + 10.0 * eligible["liquidity_percentile"]
    )

    screen.to_csv(OUTPUT_DIR / "cross_section_all.csv", index=False)
    eligible.sort_values(
        "quantitative_score",
        ascending=False,
    ).to_csv(OUTPUT_DIR / "investable_screen.csv", index=False)

    rankings: list[pd.DataFrame] = []
    for years in (1, 3, 5):
        column = f"return_{years}y"
        ranking = (
            eligible.dropna(subset=[column])
            .nlargest(25, column)
            .assign(period=f"{years}y")
        )
        rankings.append(ranking)
    pd.concat(rankings, ignore_index=True).to_csv(
        OUTPUT_DIR / "historical_top25.csv",
        index=False,
    )

    common_market_cap = float(common["current_market_cap_krw"].sum())
    detail_market_cap = float(detail["current_market_cap_krw"].sum())
    quality_counts = screen["quality_grade"].value_counts().to_dict()
    metadata = {
        "analysis_as_of": AS_OF.isoformat(),
        "history_start": HISTORY_START.isoformat(),
        "universe_snapshot_at": str(universe["snapshot_at"].dropna().max()),
        "listed_instruments": int(len(universe)),
        "listed_stocks": int(universe["stock_end_type"].eq("stock").sum()),
        "common_stock_screen": int(len(common)),
        "detailed_price_screen": int(len(detail)),
        "detailed_market_cap_coverage": (
            detail_market_cap / common_market_cap
            if common_market_cap > 0
            else None
        ),
        "eligible_investable_screen": int(len(eligible)),
        "quality_grade_counts": {
            str(key): int(value) for key, value in quality_counts.items()
        },
        "eligibility": {
            "instrument": "common stock; preferred/SPAC/REIT excluded",
            "market_cap_2026_06_30_est_krw_min": 500_000_000_000,
            "median_trading_value_60d_krw_min": 5_000_000_000,
            "source_grade": "A",
        },
        "source_notes": [
            "Naver market-cap snapshot was fetched after the analysis cutoff; "
            "June market cap is estimated using the current share count.",
            "Yahoo adjusted close is used for returns; Naver raw close is used "
            "for price-level verification and liquidity.",
            "The universe is a current-survivor screen and excludes delisted stocks.",
            "The detailed screen covers the largest 500 common stocks, not every "
            "micro-cap security.",
        ],
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
