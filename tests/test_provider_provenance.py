from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from krx_ai_trader.config import Security, Universe
from krx_ai_trader.data.provider import MarketDataError, YahooChartProvider


def _yahoo_frame(
    security: Security,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    closes = pd.Series(range(100, 100 + len(dates)), dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": security.ticker,
            "open": closes,
            "high": closes + 1.0,
            "low": closes - 1.0,
            "close": closes,
            "volume": 1_000.0,
            "raw_open": closes,
            "raw_high": closes + 1.0,
            "raw_low": closes - 1.0,
            "raw_close": closes,
            "adjustment_factor": 1.0,
            "name": security.name,
            "market": security.market,
            "source_symbol": security.yahoo_symbol,
            "repaired_from_naver": False,
        }
    )


def _naver_frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    closes = pd.Series(range(100, 100 + len(dates)), dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": closes + 1.0,
            "low": closes - 1.0,
            "close": closes,
            "volume": 1_000.0,
        }
    )


def test_yahoo_and_naver_raw_snapshots_are_content_addressed_and_immutable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    security = Security("005930", "삼성전자", "KOSPI", "005930.KS")
    trading_date = pd.Timestamp("2026-01-02 06:00:00", tz="UTC")
    yahoo_payload: dict[str, Any] = {
        "chart": {
            "error": None,
            "result": [
                {
                    "events": {},
                    "timestamp": [int(trading_date.timestamp())],
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0],
                                "high": [101.0],
                                "low": [99.0],
                                "close": [100.0],
                                "volume": [1_000],
                            }
                        ],
                        "adjclose": [{"adjclose": [100.0]}],
                    },
                }
            ],
        }
    }
    naver_payload = (
        b'<?xml version="1.0" encoding="euc-kr"?>'
        b'<protocol><chartdata><item data="20260102|100|101|99|100|1000"/>'
        b"</chartdata></protocol>"
    )

    class Response:
        def __init__(self, url: str) -> None:
            self.url = url
            self.content = naver_payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            assert "query1.finance.yahoo.com" in self.url
            return yahoo_payload

    class Session:
        def __enter__(self) -> Session:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def get(self, url: str, **kwargs: object) -> Response:
            return Response(url)

    monkeypatch.setattr(
        YahooChartProvider,
        "_session",
        staticmethod(lambda: Session()),
    )
    provider = YahooChartProvider(cache_dir=tmp_path)

    provider._fetch_one(
        security,
        date(2026, 1, 2),
        date(2026, 1, 2),
    )
    provider._fetch_naver_adjusted(
        security.ticker,
        date(2026, 1, 2),
        date(2026, 1, 2),
    )

    records = sorted(
        provider._raw_snapshot_records.values(),
        key=lambda record: str(record["provider"]),
    )
    assert [record["provider"] for record in records] == [
        "naver_fchart",
        "yahoo_chart",
    ]
    yahoo_record = next(
        record for record in records if record["provider"] == "yahoo_chart"
    )
    naver_record = next(
        record for record in records if record["provider"] == "naver_fchart"
    )
    yahoo_path = tmp_path / str(yahoo_record["relative_path"])
    naver_path = tmp_path / str(naver_record["relative_path"])
    canonical_yahoo = json.dumps(
        yahoo_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert yahoo_path.read_bytes() == canonical_yahoo
    assert naver_path.read_bytes() == naver_payload
    assert yahoo_record["sha256"] in yahoo_path.name
    assert naver_record["sha256"] in naver_path.name

    original_modified_at = yahoo_path.stat().st_mtime_ns
    provider._store_raw_snapshot(
        canonical_yahoo,
        provider="yahoo_chart",
        ticker=security.ticker,
        source_symbol=security.yahoo_symbol,
        media_type="application/json",
        extension="json",
        source_url=f"{provider.base_url}/{security.yahoo_symbol}",
    )
    assert yahoo_path.stat().st_mtime_ns == original_modified_at

    yahoo_path.write_bytes(b"tampered")
    with pytest.raises(MarketDataError, match="raw snapshot was modified"):
        provider._store_raw_snapshot(
            canonical_yahoo,
            provider="yahoo_chart",
            ticker=security.ticker,
            source_symbol=security.yahoo_symbol,
            media_type="application/json",
            extension="json",
            source_url=f"{provider.base_url}/{security.yahoo_symbol}",
        )


@pytest.mark.parametrize("tampered_artifact", ["bars", "source_audit", "raw"])
def test_cache_reuse_rejects_tampered_artifact_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tampered_artifact: str,
) -> None:
    start = date(2026, 1, 2)
    security = Security(
        "069500",
        "KODEX 200",
        "KOSPI",
        "069500.KS",
        "ETF",
    )
    universe = Universe(securities=(), benchmark=security)
    dates = pd.DatetimeIndex([pd.Timestamp(start)])
    yahoo = _yahoo_frame(security, dates)
    naver = _naver_frame(dates)
    provider = YahooChartProvider(cache_dir=tmp_path, max_workers=1)
    fetch_count = 0

    def fake_fetch_one(
        requested: Security,
        requested_start: date,
        requested_end: date,
    ) -> pd.DataFrame:
        nonlocal fetch_count
        fetch_count += 1
        assert requested == security
        provider._store_raw_snapshot(
            b'{"synthetic":"fixture"}',
            provider="yahoo_chart",
            ticker=requested.ticker,
            source_symbol=requested.yahoo_symbol,
            media_type="application/json",
            extension="json",
            source_url=f"{provider.base_url}/{requested.yahoo_symbol}",
        )
        return yahoo.copy()

    monkeypatch.setattr(provider, "_fetch_one", fake_fetch_one)
    monkeypatch.setattr(
        provider,
        "_fetch_all_naver",
        lambda *args: {security.ticker: naver.copy()},
    )

    result = provider.fetch(universe, start, start)
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["cache_schema_version"] == 7
    assert len(metadata["raw_snapshots"]) == 1
    assert set(metadata["artifacts"]) == {"bars", "source_audit"}
    assert fetch_count == 1
    cached_result = provider.fetch(universe, start, start)
    assert fetch_count == 1
    pd.testing.assert_frame_equal(cached_result.bars, result.bars)

    if tampered_artifact == "raw":
        artifact_record = metadata["raw_snapshots"][0]
    else:
        artifact_record = metadata["artifacts"][tampered_artifact]
    artifact_path = result.metadata_path.parent / artifact_record["relative_path"]
    artifact_path.write_bytes(b"tampered")

    with pytest.raises(MarketDataError, match="digest mismatch"):
        provider.fetch(universe, start, start)
    assert fetch_count == 1


def test_source_wide_session_partial_coverage_is_not_fully_recovered(
    tmp_path: Path,
) -> None:
    dates = pd.bdate_range("2026-01-02", periods=4)
    asset = Security("005930", "삼성전자", "KOSPI", "005930.KS")
    benchmark = Security(
        "069500",
        "KODEX 200",
        "KOSPI",
        "069500.KS",
        "ETF",
    )
    universe = Universe(securities=(asset,), benchmark=benchmark)
    yahoo = pd.concat(
        [
            _yahoo_frame(asset, dates[:3]),
            _yahoo_frame(benchmark, dates[:3]),
        ],
        ignore_index=True,
    )
    provider = YahooChartProvider(cache_dir=tmp_path)

    _, _, stats = provider._audit_and_reconcile(
        yahoo,
        {
            asset.ticker: _naver_frame(dates[:3]),
            benchmark.ticker: _naver_frame(dates),
        },
        universe,
    )

    missing_session = dates[3].date().isoformat()
    assert stats["yahoo_source_wide_missing_sessions"] == [missing_session]
    assert stats["recovered_source_wide_sessions"] == []
    assert stats["partially_recovered_source_wide_sessions"] == [missing_session]
    assert stats["excluded_source_wide_sessions"] == []
    assert stats["source_wide_session_coverage"] == [
        {
            "date": missing_session,
            "status": "partial",
            "expected_ticker_count": 2,
            "recovered_ticker_count": 1,
            "coverage_fraction": 0.5,
            "recovered_tickers": [benchmark.ticker],
            "missing_tickers": [asset.ticker],
        }
    ]
