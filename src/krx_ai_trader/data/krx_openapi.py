from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from krx_ai_trader.config import Universe


class KrxOpenApiError(RuntimeError):
    """Raised when an official KRX Open API response cannot be trusted."""


@dataclass(frozen=True)
class KrxFetchResult:
    bars: pd.DataFrame
    manifest_path: Path
    raw_cache_dir: Path


class KrxOpenApiDailyProvider:
    """Official, unadjusted KRX daily OHLCV snapshots.

    The API returns a full market snapshot for one business date. Raw responses
    are cached immutably with their SHA-256 digest so a later refresh can be
    reconciled without silently replacing the evidence used by a backtest.
    """

    base_url = "https://data-dbg.krx.co.kr/svc/apis"
    endpoints = {
        "KOSPI": "sto/stk_bydd_trd",
        "KOSDAQ": "sto/ksq_bydd_trd",
        "ETF": "etp/etf_bydd_trd",
    }

    def __init__(
        self,
        cache_dir: str | Path = "data/krx_openapi",
        *,
        auth_key: str | None = None,
        request_interval_seconds: float = 0.05,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.raw_cache_dir = self.cache_dir / "raw"
        self.raw_cache_dir.mkdir(parents=True, exist_ok=True)
        self.auth_key = (
            auth_key
            or os.getenv("KRX_OPENAPI_AUTH_KEY")
            or os.getenv("KRX_OPEN_API_AUTH_KEY")
        )
        self.request_interval_seconds = max(0.0, request_interval_seconds)

    @staticmethod
    def _session() -> requests.Session:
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
        return session

    @staticmethod
    def _business_dates(start: date, end: date) -> list[date]:
        if end < start:
            raise ValueError("end must be on or after start")
        values: list[date] = []
        current = start
        while current <= end:
            if current.weekday() < 5:
                values.append(current)
            current += timedelta(days=1)
        return values

    @staticmethod
    def _number(value: Any) -> float:
        if value in (None, ""):
            return float("nan")
        return float(str(value).replace(",", ""))

    @staticmethod
    def _ticker(row: dict[str, Any]) -> str:
        short_code = row.get("ISU_SRT_CD") or row.get("ISU_CD")
        if not short_code:
            return ""
        value = str(short_code).strip()
        if len(value) == 12 and value.startswith("KR"):
            return value[3:9]
        return value[-6:]

    def _legacy_cache_path(self, market: str, trading_date: date) -> Path:
        """Return the pre-content-addressed cache path, for read compatibility."""
        return (
            self.raw_cache_dir
            / market.lower()
            / f"{trading_date:%Y%m%d}.json"
        )

    def _version_cache_dir(self, market: str, trading_date: date) -> Path:
        return (
            self.raw_cache_dir
            / market.lower()
            / f"{trading_date:%Y%m%d}"
        )

    def _version_cache_path(
        self,
        market: str,
        trading_date: date,
        digest: str,
    ) -> Path:
        return self._version_cache_dir(market, trading_date) / f"{digest}.json"

    @staticmethod
    def _encoded_payload(payload: dict[str, Any]) -> bytes:
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()

    def _read_cached_snapshot(
        self,
        cache_path: Path,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            envelope = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KrxOpenApiError(
                f"Invalid cached KRX envelope: {cache_path}"
            ) from exc
        if not isinstance(envelope, dict):
            raise KrxOpenApiError(
                f"Invalid cached KRX envelope: {cache_path}"
            )
        payload = envelope.get("payload")
        if not isinstance(payload, dict):
            raise KrxOpenApiError(f"Invalid cached KRX payload: {cache_path}")
        expected_digest = envelope.get("sha256")
        if not isinstance(expected_digest, str):
            raise KrxOpenApiError(
                f"KRX cache digest is missing: {cache_path}"
            )
        digest = hashlib.sha256(self._encoded_payload(payload)).hexdigest()
        if digest != expected_digest:
            raise KrxOpenApiError(f"KRX cache digest mismatch: {cache_path}")

        # Versioned cache filenames are themselves part of the evidence chain.
        # Legacy YYYYMMDD.json caches do not have a digest filename.
        if (
            len(cache_path.stem) == 64
            and all(char in "0123456789abcdef" for char in cache_path.stem)
            and cache_path.stem != digest
        ):
            raise KrxOpenApiError(
                f"KRX cache filename digest mismatch: {cache_path}"
            )
        return payload, envelope

    def _latest_cached_snapshot(
        self,
        market: str,
        trading_date: date,
    ) -> tuple[dict[str, Any], dict[str, Any], Path] | None:
        version_dir = self._version_cache_dir(market, trading_date)
        candidates = (
            sorted(version_dir.glob("*.json"))
            if version_dir.exists()
            else []
        )
        legacy_path = self._legacy_cache_path(market, trading_date)
        if legacy_path.exists():
            candidates.append(legacy_path)
        if not candidates:
            return None

        validated: list[
            tuple[dict[str, Any], dict[str, Any], Path]
        ] = []
        for cache_path in candidates:
            payload, envelope = self._read_cached_snapshot(cache_path)
            validated.append((payload, envelope, cache_path))

        # fetched_at_utc is recorded before an immutable version is created.
        # mtime and path only provide deterministic ordering for legacy/tied data.
        return max(
            validated,
            key=lambda item: (
                str(item[1].get("fetched_at_utc", "")),
                item[2].stat().st_mtime_ns,
                str(item[2]),
            ),
        )

    def _request_snapshot(
        self,
        session: requests.Session,
        market: str,
        trading_date: date,
        *,
        refresh: bool,
    ) -> tuple[dict[str, Any], dict[str, Any], Path]:
        if not refresh:
            cached = self._latest_cached_snapshot(market, trading_date)
            if cached is not None:
                return cached

        if not self.auth_key:
            raise KrxOpenApiError(
                "KRX Open API key is unavailable. Set KRX_OPENAPI_AUTH_KEY "
                "after KRX Data Marketplace approval."
            )
        endpoint = self.endpoints[market]
        url = f"{self.base_url}/{endpoint}"
        response = session.get(
            url,
            params={"basDd": f"{trading_date:%Y%m%d}"},
            headers={"AUTH_KEY": self.auth_key},
            timeout=30,
        )
        if response.status_code == 401:
            raise KrxOpenApiError(
                "KRX Open API rejected the key or this service has not been approved"
            )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise KrxOpenApiError(
                f"KRX returned a non-object response for {market} {trading_date}"
            )
        encoded = self._encoded_payload(payload)
        digest = hashlib.sha256(encoded).hexdigest()
        envelope: dict[str, Any] = {
            "provider": "KRX Data Marketplace Open API",
            "endpoint": endpoint,
            "business_date": trading_date.isoformat(),
            "fetched_at_utc": datetime.now(UTC).isoformat(),
            "sha256": digest,
            "payload": payload,
        }
        cache_path = self._version_cache_path(
            market,
            trading_date,
            digest,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Exclusive creation makes the raw evidence immutable even if two
            # refreshes race. A repeated payload reuses the existing version.
            with cache_path.open("x", encoding="utf-8") as cache_file:
                json.dump(
                    envelope,
                    cache_file,
                    ensure_ascii=False,
                    indent=2,
                )
        except FileExistsError:
            payload, envelope = self._read_cached_snapshot(cache_path)
        if self.request_interval_seconds:
            time.sleep(self.request_interval_seconds)
        return payload, envelope, cache_path

    @staticmethod
    def _rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
        rows = payload.get("OutBlock_1")
        if rows is None:
            # KRX error envelopes vary by service. Never treat one as a quiet
            # holiday because doing so would create a false missing session.
            error_message = (
                payload.get("message")
                or payload.get("msg1")
                or payload.get("resultMsg")
            )
            if error_message:
                raise KrxOpenApiError(f"KRX response error: {error_message}")
            raise KrxOpenApiError("KRX response is missing OutBlock_1")
        if not isinstance(rows, list):
            raise KrxOpenApiError("KRX OutBlock_1 must be a list")
        return [row for row in rows if isinstance(row, dict)]

    def fetch(
        self,
        universe: Universe,
        start: date,
        end: date,
        *,
        refresh: bool = False,
    ) -> KrxFetchResult:
        ticker_set = {
            security.ticker for security in universe.all_securities
        }
        markets = {
            (
                "ETF"
                if security.instrument_type.upper() == "ETF"
                else security.market.upper()
            )
            for security in universe.all_securities
        }
        unsupported = sorted(markets.difference(self.endpoints))
        if unsupported:
            raise ValueError(f"Unsupported KRX markets: {unsupported}")

        records: list[dict[str, Any]] = []
        raw_files: list[dict[str, Any]] = []
        with self._session() as session:
            for trading_date in self._business_dates(start, end):
                for market in sorted(markets):
                    payload, envelope, raw_cache_path = self._request_snapshot(
                        session,
                        market,
                        trading_date,
                        refresh=refresh,
                    )
                    raw_files.append(
                        {
                            "market": market,
                            "business_date": trading_date.isoformat(),
                            "endpoint": envelope["endpoint"],
                            "sha256": envelope["sha256"],
                            "raw_cache_path": str(
                                raw_cache_path.resolve()
                            ),
                        }
                    )
                    for row in self._rows(payload):
                        ticker = self._ticker(row)
                        if ticker not in ticker_set:
                            continue
                        records.append(
                            {
                                "date": pd.Timestamp(
                                    row.get("BAS_DD")
                                    or f"{trading_date:%Y%m%d}"
                                ),
                                "ticker": ticker,
                                "open": self._number(row.get("TDD_OPNPRC")),
                                "high": self._number(row.get("TDD_HGPRC")),
                                "low": self._number(row.get("TDD_LWPRC")),
                                "close": self._number(row.get("TDD_CLSPRC")),
                                "volume": self._number(row.get("ACC_TRDVOL")),
                                "market": market,
                                "source": "KRX_OPEN_API",
                            }
                        )

        if not records:
            raise KrxOpenApiError("KRX returned no rows for the requested universe")
        flat = (
            pd.DataFrame(records)
            .drop_duplicates(["date", "ticker"], keep="last")
            .sort_values(["date", "ticker"])
        )
        invalid = (
            (flat[["open", "high", "low", "close"]] <= 0).any(axis=1)
            | (flat["high"] < flat[["open", "close"]].max(axis=1))
            | (flat["low"] > flat[["open", "close"]].min(axis=1))
            | (flat["volume"] < 0)
        )
        if invalid.any():
            sample = flat.loc[invalid, ["date", "ticker"]].head(5)
            raise KrxOpenApiError(
                "KRX returned invalid OHLCV rows: "
                + sample.to_dict(orient="records").__repr__()
            )

        manifest_path = self.cache_dir / (
            f"manifest_{start.isoformat()}_{end.isoformat()}.json"
        )
        manifest = {
            "provider": "KRX Data Marketplace Open API",
            "requested_start": start.isoformat(),
            "requested_end": end.isoformat(),
            "row_count": int(len(flat)),
            "tickers": sorted(flat["ticker"].unique().tolist()),
            "raw_snapshots": raw_files,
            "generated_at_utc": datetime.now(UTC).isoformat(),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return KrxFetchResult(
            bars=flat.set_index(["date", "ticker"]).sort_index(),
            manifest_path=manifest_path,
            raw_cache_dir=self.raw_cache_dir,
        )
