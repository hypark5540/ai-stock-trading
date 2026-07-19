from __future__ import annotations

import hashlib
import json
import threading
import xml.etree.ElementTree as element_tree
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from krx_ai_trader.config import Security, Universe


class MarketDataError(RuntimeError):
    """Raised when a market-data response is missing or structurally invalid."""


@dataclass(frozen=True)
class FetchResult:
    bars: pd.DataFrame
    cache_path: Path
    metadata_path: Path
    audit_path: Path | None = None


@dataclass(frozen=True)
class SourceAuditConfig:
    """Causal Yahoo/Naver reconciliation thresholds for research bars."""

    normalization_lookback: int = 20
    min_prior_overlap: int = 3
    factor_jump_tolerance: float = 0.0005
    price_warning_bps: float = 25.0
    close_quarantine_bps: float = 50.0
    ohlc_quarantine_bps: float = 100.0
    volume_warning_fraction: float = 0.02
    volume_quarantine_fraction: float = 0.20
    broad_zero_flat_fraction: float = 0.80
    regime_confirmation_rows: int = 3
    regime_stability_bps: float = 5.0


class YahooChartProvider:
    """Research-only adjusted daily OHLCV provider backed by Yahoo's chart endpoint.

    Yahoo is convenient for a reproducible local baseline but is not a licensed KRX
    point-in-time security master. Raw close and the adjustment factor are preserved so
    downstream checks can distinguish signal prices from hypothetical execution prices.
    """

    base_url = "https://query1.finance.yahoo.com/v8/finance/chart"
    cache_schema_version = 7

    def __init__(
        self,
        cache_dir: str | Path = "data/cache",
        max_workers: int = 8,
        audit_config: SourceAuditConfig | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_workers = max_workers
        self.audit_config = audit_config or SourceAuditConfig()
        self._excluded_source_wide_sessions: list[str] = []
        self._corporate_action_dates: dict[str, set[pd.Timestamp]] = {}
        self._action_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._raw_snapshot_records: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _sha256_bytes(payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _safe_relative_path(value: object) -> Path:
        relative = Path(str(value))
        if relative.is_absolute() or ".." in relative.parts:
            raise MarketDataError(f"Unsafe cache artifact path in metadata: {value!r}")
        return relative

    def _store_raw_snapshot(
        self,
        payload: bytes,
        *,
        provider: str,
        ticker: str,
        media_type: str,
        extension: str,
        source_url: str,
        source_symbol: str | None = None,
    ) -> dict[str, Any]:
        """Store one immutable content-addressed response and record its provenance."""

        normalized_extension = extension.removeprefix(".").lower()
        if not normalized_extension.isalnum():
            raise MarketDataError(f"Unsafe raw snapshot extension: {extension!r}")
        digest = self._sha256_bytes(payload)
        relative_path = (
            Path("raw")
            / "sha256"
            / digest[:2]
            / f"{digest}.{normalized_extension}"
        )
        snapshot_path = self.cache_dir / relative_path
        record: dict[str, Any] = {
            "provider": provider,
            "ticker": ticker,
            "sha256": digest,
            "relative_path": relative_path.as_posix(),
            "path_base": "metadata_directory",
            "size_bytes": len(payload),
            "media_type": media_type,
            "source_url": source_url,
        }
        if source_symbol is not None:
            record["source_symbol"] = source_symbol

        with self._snapshot_lock:
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            if snapshot_path.exists():
                observed_digest = self._sha256_file(snapshot_path)
                if observed_digest != digest:
                    raise MarketDataError(
                        "Content-addressed raw snapshot was modified: "
                        f"{relative_path.as_posix()}"
                    )
            else:
                try:
                    with snapshot_path.open("xb") as destination:
                        destination.write(payload)
                except FileExistsError:
                    observed_digest = self._sha256_file(snapshot_path)
                    if observed_digest != digest:
                        raise MarketDataError(
                            "Content-addressed raw snapshot was modified concurrently: "
                            f"{relative_path.as_posix()}"
                        ) from None
            self._raw_snapshot_records[(provider, ticker, digest)] = record
        return record

    @classmethod
    def _verify_artifact_record(
        cls,
        record: object,
        *,
        metadata_directory: Path,
        label: str,
        expected_path: Path | None = None,
    ) -> Path:
        if not isinstance(record, dict):
            raise MarketDataError(f"Missing {label} digest record in cache metadata")
        relative_path = cls._safe_relative_path(record.get("relative_path"))
        artifact_path = metadata_directory / relative_path
        try:
            artifact_path.resolve().relative_to(metadata_directory.resolve())
        except ValueError as exc:
            raise MarketDataError(f"{label} cache artifact escapes its metadata directory") from exc
        if expected_path is not None and artifact_path.resolve() != expected_path.resolve():
            raise MarketDataError(f"{label} metadata path does not match the requested cache")
        if not artifact_path.is_file():
            raise MarketDataError(f"{label} cache artifact is missing: {relative_path.as_posix()}")
        expected_digest = str(record.get("sha256", ""))
        observed_digest = cls._sha256_file(artifact_path)
        if len(expected_digest) != 64 or observed_digest != expected_digest:
            raise MarketDataError(
                f"{label} cache digest mismatch: {relative_path.as_posix()}"
            )
        expected_size = record.get("size_bytes")
        if expected_size is not None and artifact_path.stat().st_size != int(expected_size):
            raise MarketDataError(
                f"{label} cache size mismatch: {relative_path.as_posix()}"
            )
        return artifact_path

    @classmethod
    def _verify_cached_artifacts(
        cls,
        metadata: dict[str, Any],
        *,
        metadata_path: Path,
        cache_path: Path,
        audit_path: Path,
    ) -> None:
        artifacts = metadata.get("artifacts")
        if not isinstance(artifacts, dict):
            raise MarketDataError("Cache metadata has no transformed artifact digests")
        cls._verify_artifact_record(
            artifacts.get("bars"),
            metadata_directory=metadata_path.parent,
            label="bars",
            expected_path=cache_path,
        )
        cls._verify_artifact_record(
            artifacts.get("source_audit"),
            metadata_directory=metadata_path.parent,
            label="source audit",
            expected_path=audit_path,
        )
        raw_snapshots = metadata.get("raw_snapshots")
        if not isinstance(raw_snapshots, list):
            raise MarketDataError("Cache metadata has no raw snapshot digest records")
        for index, record in enumerate(raw_snapshots):
            raw_path = cls._verify_artifact_record(
                record,
                metadata_directory=metadata_path.parent,
                label=f"raw snapshot {index}",
            )
            if not isinstance(record, dict):
                raise MarketDataError(
                    f"Missing raw snapshot {index} digest record in cache metadata"
                )
            if raw_path.stem != str(record.get("sha256", "")):
                raise MarketDataError(
                    f"Raw snapshot {index} path is not content-addressed by its digest"
                )

    @classmethod
    def _artifact_record(
        cls,
        path: Path,
        *,
        metadata_directory: Path,
    ) -> dict[str, Any]:
        try:
            relative_path = path.resolve().relative_to(metadata_directory.resolve())
        except ValueError as exc:
            raise MarketDataError(
                f"Cache artifact must be inside the metadata directory: {path}"
            ) from exc
        return {
            "sha256": cls._sha256_file(path),
            "relative_path": relative_path.as_posix(),
            "path_base": "metadata_directory",
            "size_bytes": path.stat().st_size,
        }

    @staticmethod
    def _universe_fingerprint(universe: Universe) -> str:
        payload = [
            {
                "ticker": security.ticker,
                "name": security.name,
                "market": security.market,
                "instrument_type": security.instrument_type,
                "yahoo_symbol": security.yahoo_symbol,
            }
            for security in universe.all_securities
        ]
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _event_dates(result: dict[str, Any]) -> set[pd.Timestamp]:
        dates: set[pd.Timestamp] = set()
        events = result.get("events") or {}
        for event_type in ("dividends", "splits"):
            for key, event in (events.get(event_type) or {}).items():
                timestamp = event.get("date", key)
                try:
                    value = (
                        pd.to_datetime(int(timestamp), unit="s", utc=True)
                        .tz_convert("Asia/Seoul")
                        .tz_localize(None)
                        .normalize()
                    )
                except (TypeError, ValueError, OverflowError):
                    continue
                dates.add(pd.Timestamp(value))
        return dates

    @staticmethod
    def _epoch(day: date) -> int:
        value = datetime.combine(day, time.min, tzinfo=UTC)
        return int(value.timestamp())

    @staticmethod
    def _session() -> requests.Session:
        retry = Retry(
            total=4,
            connect=4,
            read=4,
            backoff_factor=0.4,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.headers.update({"User-Agent": "krx-ai-trader/0.1 research"})
        return session

    @staticmethod
    def _naver_adjusted_scales(
        naver_close: pd.Series,
        yahoo_adjusted_close: pd.Series,
        target_dates: pd.DatetimeIndex,
        *,
        lookback: int = 20,
        min_prior_overlap: int = 3,
    ) -> pd.Series:
        """Return prior-only Yahoo/Naver normalization scales.

        The target row is deliberately excluded from its own calibration, and no
        following observation is consulted. Corporate-action segmentation is handled
        by the full-source reconciler before this helper is called.
        """

        calibration = pd.concat(
            [
                pd.to_numeric(yahoo_adjusted_close, errors="coerce").rename("yahoo"),
                pd.to_numeric(naver_close, errors="coerce").rename("naver"),
            ],
            axis=1,
            join="inner",
        ).dropna()
        calibration = calibration.loc[(calibration["yahoo"] > 0) & (calibration["naver"] > 0)]
        ratios = (
            calibration["yahoo"]
            .div(calibration["naver"])
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .sort_index()
        )
        if ratios.empty:
            raise MarketDataError("No Yahoo/Naver overlap exists for price normalization")

        scales: dict[pd.Timestamp, float] = {}
        for target_date in target_dates:
            target = pd.Timestamp(target_date)
            prior = ratios.loc[ratios.index < target].tail(lookback)
            if len(prior) < min_prior_overlap:
                raise MarketDataError(
                    "Insufficient prior Yahoo/Naver overlap for repair on "
                    f"{target.date()}: {len(prior)} < {min_prior_overlap}"
                )
            scales[target] = float(prior.median())
        return pd.Series(scales, dtype=float).reindex(target_dates)

    @staticmethod
    def _guarded_prior_values(
        values: pd.Series,
        target_dates: pd.DatetimeIndex,
        *,
        value_name: str,
        jump_tolerance: float = 0.0005,
        allow_unresolved: bool = False,
        corporate_action_dates: set[pd.Timestamp] | None = None,
    ) -> pd.Series:
        """Fill a missing point from prior values without consulting future rows."""

        observed = (
            pd.to_numeric(values, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .sort_index()
        )
        observed = observed.loc[observed > 0]
        if observed.empty:
            raise MarketDataError(f"No observed {value_name} values are available")

        resolved: dict[pd.Timestamp, float] = {}
        for target_date in target_dates:
            target = pd.Timestamp(target_date)
            if target in observed.index:
                resolved[target] = float(observed.loc[target])
                continue
            prior = observed.loc[observed.index < target]
            if prior.empty:
                if allow_unresolved:
                    resolved[target] = float("nan")
                    continue
                raise MarketDataError(f"No prior {value_name} exists for repair on {target.date()}")
            prior_value = float(prior.iloc[-1])
            action_dates = corporate_action_dates or set()
            actions_since_reference = [
                action for action in action_dates if prior.index[-1] < action <= target
            ]
            if actions_since_reference:
                if allow_unresolved:
                    resolved[target] = float("nan")
                    continue
                raise MarketDataError(
                    f"{value_name} crosses a corporate-action boundary on {target.date()}"
                )
            resolved[target] = prior_value
        return pd.Series(resolved, dtype=float).reindex(target_dates)

    def _fetch_one(self, security: Security, start: date, end: date) -> pd.DataFrame:
        params = {
            "period1": self._epoch(start),
            "period2": self._epoch(end + timedelta(days=1)),
            "interval": "1d",
            "events": "div,splits",
        }
        with self._session() as session:
            response = session.get(
                f"{self.base_url}/{security.yahoo_symbol}",
                params=params,
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
        try:
            canonical_payload = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise MarketDataError(
                f"{security.ticker}: Yahoo response cannot be canonically serialized"
            ) from exc
        self._store_raw_snapshot(
            canonical_payload,
            provider="yahoo_chart",
            ticker=security.ticker,
            source_symbol=security.yahoo_symbol,
            media_type="application/json",
            extension="json",
            source_url=f"{self.base_url}/{security.yahoo_symbol}",
        )

        chart = payload.get("chart", {})
        if chart.get("error"):
            raise MarketDataError(f"{security.ticker}: {chart['error']}")
        results = chart.get("result") or []
        if not results:
            raise MarketDataError(f"{security.ticker}: empty Yahoo chart result")
        result = results[0]
        action_dates = self._event_dates(result)
        with self._action_lock:
            self._corporate_action_dates[security.ticker] = action_dates
        timestamps = result.get("timestamp") or []
        quotes = (result.get("indicators", {}).get("quote") or [{}])[0]
        adjusted_rows = result.get("indicators", {}).get("adjclose") or [{}]
        adjusted = adjusted_rows[0].get("adjclose") or quotes.get("close") or []
        if not timestamps or len(adjusted) != len(timestamps):
            raise MarketDataError(f"{security.ticker}: timestamp/price length mismatch")

        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(timestamps, unit="s", utc=True)
                .tz_convert("Asia/Seoul")
                .tz_localize(None)
                .normalize(),
                "raw_open": quotes.get("open"),
                "raw_high": quotes.get("high"),
                "raw_low": quotes.get("low"),
                "raw_close": quotes.get("close"),
                "volume": quotes.get("volume"),
                "adj_close": adjusted,
            }
        )
        frame = frame.loc[
            frame["date"].between(pd.Timestamp(start), pd.Timestamp(end))
        ].reset_index(drop=True)
        raw_close = pd.to_numeric(frame["raw_close"], errors="coerce")
        adj_close = pd.to_numeric(frame["adj_close"], errors="coerce")
        adjustment_factor = adj_close.div(raw_close).replace(
            [np.inf, -np.inf],
            np.nan,
        )
        for column in ("raw_open", "raw_high", "raw_low", "raw_close", "volume"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["adjustment_factor"] = adjustment_factor
        for column in ("open", "high", "low", "close"):
            raw_column = "raw_close" if column == "close" else f"raw_{column}"
            frame[column] = frame[raw_column] * adjustment_factor
        frame["repaired_from_naver"] = False
        frame["ticker"] = security.ticker
        frame["name"] = security.name
        frame["market"] = security.market
        frame["source_symbol"] = security.yahoo_symbol
        frame = frame[
            [
                "date",
                "ticker",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "raw_open",
                "raw_high",
                "raw_low",
                "raw_close",
                "adjustment_factor",
                "name",
                "market",
                "source_symbol",
                "repaired_from_naver",
            ]
        ]
        return frame.dropna(subset=["date"])

    def _fetch_naver_adjusted(
        self,
        ticker: str,
        start: date,
        end: date,
    ) -> pd.DataFrame:
        with self._session() as session:
            response = session.get(
                "https://fchart.stock.naver.com/sise.nhn",
                params={
                    "symbol": ticker,
                    "timeframe": "day",
                    "count": 2500,
                    "requestType": "0",
                },
                timeout=30,
            )
            response.raise_for_status()
            raw_response = bytes(response.content)
        self._store_raw_snapshot(
            raw_response,
            provider="naver_fchart",
            ticker=ticker,
            media_type="application/xml",
            extension="xml",
            source_url="https://fchart.stock.naver.com/sise.nhn",
        )
        # ElementTree's byte parser can reject the endpoint's EUC-KR declaration.
        root = element_tree.fromstring(raw_response.decode("euc-kr"))
        rows: list[dict[str, object]] = []
        for item in root.findall(".//item"):
            values = (item.attrib.get("data") or "").split("|")
            if len(values) != 6:
                continue
            trading_date = datetime.strptime(values[0], "%Y%m%d").date()
            if start <= trading_date <= end:
                rows.append(
                    {
                        "date": pd.Timestamp(trading_date),
                        "open": float(values[1]),
                        "high": float(values[2]),
                        "low": float(values[3]),
                        "close": float(values[4]),
                        "volume": float(values[5]),
                    }
                )
        if not rows:
            raise MarketDataError(f"{ticker}: Naver fallback returned no matching rows")
        return pd.DataFrame(rows)

    @staticmethod
    def _valid_ohlcv(
        row: pd.Series | None,
        *,
        prefix: str = "",
    ) -> bool:
        if row is None:
            return False
        fields = [f"{prefix}{field}" for field in ("open", "high", "low", "close")]
        try:
            prices = pd.to_numeric(row[fields], errors="coerce").to_numpy(dtype=float)
            volume = float(pd.to_numeric(row["volume"], errors="coerce"))
        except (KeyError, TypeError, ValueError):
            return False
        if not np.isfinite(prices).all() or not np.isfinite(volume):
            return False
        open_price, high, low, close = prices
        return bool(
            (prices > 0).all()
            and volume >= 0
            and high >= max(open_price, close)
            and low <= min(open_price, close)
            and high >= low
        )

    @staticmethod
    def _zero_volume_flat(
        row: pd.Series | None,
        *,
        prefix: str = "",
    ) -> bool:
        if row is None:
            return False
        fields = [f"{prefix}{field}" for field in ("open", "high", "low", "close")]
        try:
            prices = pd.to_numeric(row[fields], errors="coerce").to_numpy(dtype=float)
            volume = float(pd.to_numeric(row["volume"], errors="coerce"))
        except (KeyError, TypeError, ValueError):
            return False
        if not np.isfinite(prices).all() or not np.isfinite(volume):
            return False
        return bool(volume == 0 and np.allclose(prices, prices[0], rtol=0, atol=1e-12))

    @staticmethod
    def _difference_bps(primary: float, secondary: float) -> float:
        if not np.isfinite(primary) or not np.isfinite(secondary) or primary <= 0 or secondary <= 0:
            return float("nan")
        return float(abs(primary / secondary - 1.0) * 10_000)

    def _fetch_all_naver(
        self,
        securities: tuple[Security, ...],
        start: date,
        end: date,
    ) -> dict[str, pd.DataFrame]:
        frames: dict[str, pd.DataFrame] = {}
        failures: list[str] = []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(securities))) as executor:
            futures = {
                executor.submit(
                    self._fetch_naver_adjusted,
                    security.ticker,
                    start,
                    end,
                ): security
                for security in securities
            }
            for future in as_completed(futures):
                security = futures[future]
                try:
                    frame = future.result().copy()
                    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
                    frames[security.ticker] = (
                        frame.drop_duplicates("date", keep="last")
                        .sort_values("date")
                        .reset_index(drop=True)
                    )
                except Exception as exc:
                    failures.append(f"{security.ticker} ({security.name}): {exc}")
        if failures:
            raise MarketDataError(
                "Failed to fetch full Naver audit history:\n" + "\n".join(failures)
            )
        return frames

    def _reconcile_ticker(
        self,
        security: Security,
        yahoo: pd.DataFrame,
        naver: pd.DataFrame,
        calendar_dates: pd.DatetimeIndex,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        config = self.audit_config
        yahoo_indexed = yahoo.drop_duplicates("date", keep="last").set_index("date").sort_index()
        naver_indexed = naver.drop_duplicates("date", keep="last").set_index("date").sort_index()
        available_dates = pd.DatetimeIndex(
            sorted((set(yahoo_indexed.index) | set(naver_indexed.index)) & set(calendar_dates))
        )
        action_dates = self._corporate_action_dates.get(security.ticker, set())
        adjusted_ratio_history: list[tuple[pd.Timestamp, float]] = []
        raw_ratio_history: list[tuple[pd.Timestamp, float]] = []
        pending_regime: list[tuple[pd.Timestamp, float, float]] = []
        previous_factor: float | None = None
        segment = 0
        strict_rows: list[dict[str, object]] = []
        audit_rows: list[dict[str, object]] = []

        for trading_date in available_dates:
            yahoo_row = (
                yahoo_indexed.loc[trading_date] if trading_date in yahoo_indexed.index else None
            )
            naver_row = (
                naver_indexed.loc[trading_date] if trading_date in naver_indexed.index else None
            )
            yahoo_present = yahoo_row is not None
            naver_present = naver_row is not None
            yahoo_zero_flat = self._zero_volume_flat(
                yahoo_row,
                prefix="raw_",
            )
            naver_zero_flat = self._zero_volume_flat(naver_row)
            yahoo_valid = (
                self._valid_ohlcv(yahoo_row, prefix="raw_")
                and not yahoo_zero_flat
                and yahoo_row is not None
                and np.isfinite(float(yahoo_row["adjustment_factor"]))
                and float(yahoo_row["adjustment_factor"]) > 0
                and self._valid_ohlcv(yahoo_row)
            )
            naver_valid = self._valid_ohlcv(naver_row) and not naver_zero_flat

            current_factor = float("nan")
            if yahoo_row is not None:
                try:
                    current_factor = float(yahoo_row["adjustment_factor"])
                except (TypeError, ValueError):
                    current_factor = float("nan")
            factor_changed = bool(
                previous_factor is not None
                and np.isfinite(current_factor)
                and current_factor > 0
                and abs(current_factor / previous_factor - 1.0) > config.factor_jump_tolerance
            )
            action_boundary = bool(trading_date in action_dates or factor_changed)
            if action_boundary:
                segment += 1
                adjusted_ratio_history = []
                raw_ratio_history = []
                pending_regime = []

            prior_ratios = adjusted_ratio_history[-config.normalization_lookback :]
            prior_raw_ratios = raw_ratio_history[-config.normalization_lookback :]
            normalization_observations = len(prior_ratios)
            normalization_factor = (
                float(np.median([value for _, value in prior_ratios]))
                if normalization_observations >= config.min_prior_overlap
                else float("nan")
            )
            raw_normalization_factor = (
                float(np.median([value for _, value in prior_raw_ratios]))
                if len(prior_raw_ratios) >= config.min_prior_overlap
                else float("nan")
            )
            normalization_reference_date = prior_ratios[-1][0] if prior_ratios else pd.NaT

            differences = {
                "open_diff_bps": float("nan"),
                "high_diff_bps": float("nan"),
                "low_diff_bps": float("nan"),
                "close_diff_bps": float("nan"),
            }
            volume_difference = float("nan")
            current_ratio = float("nan")
            current_raw_ratio = float("nan")
            if yahoo_valid and naver_valid:
                assert yahoo_row is not None
                assert naver_row is not None
                current_ratio = float(yahoo_row["close"]) / float(naver_row["close"])
                current_raw_ratio = float(yahoo_row["raw_close"]) / float(naver_row["close"])
                if np.isfinite(normalization_factor):
                    for field in ("open", "high", "low", "close"):
                        differences[f"{field}_diff_bps"] = self._difference_bps(
                            float(yahoo_row[field]),
                            float(naver_row[field]) * normalization_factor,
                        )
                    yahoo_volume = float(yahoo_row["volume"])
                    naver_volume = float(naver_row["volume"])
                    volume_difference = abs(yahoo_volume - naver_volume) / max(
                        abs(yahoo_volume),
                        abs(naver_volume),
                        1.0,
                    )

            flags: list[str] = []
            if yahoo_zero_flat:
                flags.append("yahoo_zero_volume_flat")
            if naver_zero_flat:
                flags.append("naver_zero_volume_flat")
            if action_boundary:
                flags.append("corporate_action_boundary")
            if normalization_observations < config.min_prior_overlap:
                flags.append("normalization_warmup")

            finite_price_differences = [
                value for value in differences.values() if np.isfinite(value)
            ]
            close_difference = differences["close_diff_bps"]
            max_ohlc_difference = (
                max(finite_price_differences) if finite_price_differences else float("nan")
            )
            price_warning = bool(
                finite_price_differences and max_ohlc_difference > config.price_warning_bps
            )
            price_quarantine = bool(
                np.isfinite(close_difference) and close_difference > config.close_quarantine_bps
            ) or bool(
                np.isfinite(max_ohlc_difference)
                and max_ohlc_difference > config.ohlc_quarantine_bps
            )
            volume_warning = bool(
                np.isfinite(volume_difference)
                and volume_difference > config.volume_warning_fraction
            )
            volume_quarantine = bool(
                np.isfinite(volume_difference)
                and volume_difference > config.volume_quarantine_fraction
            )
            if price_warning:
                flags.append("price_discrepancy_warning")
            if price_quarantine:
                flags.append("price_source_disagreement")
            if volume_warning:
                flags.append("volume_discrepancy_warning")
            if volume_quarantine:
                flags.append("volume_source_disagreement")

            regime_confirmed = False
            ratio_shift_bps = self._difference_bps(
                current_ratio,
                normalization_factor,
            )
            regime_candidate = bool(
                yahoo_valid
                and naver_valid
                and price_quarantine
                and np.isfinite(current_ratio)
                and np.isfinite(current_raw_ratio)
                and np.isfinite(ratio_shift_bps)
                and ratio_shift_bps > config.close_quarantine_bps
            )
            if regime_candidate:
                if pending_regime:
                    pending_median = float(np.median([value for _, value, _ in pending_regime]))
                    stable = (
                        self._difference_bps(current_ratio, pending_median)
                        <= config.regime_stability_bps
                    )
                    if not stable:
                        pending_regime = []
                pending_regime.append((trading_date, current_ratio, current_raw_ratio))
                if len(pending_regime) >= config.regime_confirmation_rows:
                    confirmed = pending_regime[-config.regime_confirmation_rows :]
                    confirmed_median = float(np.median([value for _, value, _ in confirmed]))
                    if all(
                        self._difference_bps(value, confirmed_median) <= config.regime_stability_bps
                        for _, value, _ in confirmed
                    ):
                        segment += 1
                        adjusted_ratio_history = [
                            (value_date, value) for value_date, value, _ in confirmed
                        ]
                        raw_ratio_history = [
                            (value_date, raw_value) for value_date, _, raw_value in confirmed
                        ]
                        pending_regime = []
                        regime_confirmed = True
                        flags.append("causal_ratio_regime_change")
            else:
                pending_regime = []

            selected_source: str | None = None
            audit_grade = "Q"
            if yahoo_valid and naver_valid:
                assert yahoo_row is not None
                assert naver_row is not None
                if regime_confirmed:
                    selected_source = "yahoo"
                    audit_grade = "B"
                elif np.isfinite(normalization_factor):
                    if not price_quarantine:
                        selected_source = (
                            "hybrid_yahoo_price_naver_volume" if volume_quarantine else "yahoo"
                        )
                        audit_grade = "B" if volume_warning or volume_quarantine else "A"
                else:
                    selected_source = "yahoo"
                    audit_grade = "B"
            elif yahoo_valid:
                selected_source = "yahoo"
                audit_grade = "B"
                flags.append("naver_nontrading" if naver_zero_flat else "naver_missing_or_invalid")
            elif (
                naver_valid
                and np.isfinite(normalization_factor)
                and np.isfinite(raw_normalization_factor)
            ):
                selected_source = "naver"
                audit_grade = "B"
                flags.append("causal_naver_repair")
            elif naver_valid:
                flags.append("insufficient_causal_normalization")
            else:
                flags.append("no_tradable_source_row")

            quarantined = selected_source is None
            if quarantined:
                flags.append("quarantined")
            else:
                if selected_source in {
                    "yahoo",
                    "hybrid_yahoo_price_naver_volume",
                }:
                    assert yahoo_row is not None
                    chosen = {
                        field: float(yahoo_row[field])
                        for field in (
                            "open",
                            "high",
                            "low",
                            "close",
                            "volume",
                            "raw_open",
                            "raw_high",
                            "raw_low",
                            "raw_close",
                            "adjustment_factor",
                        )
                    }
                    volume_repaired = selected_source == "hybrid_yahoo_price_naver_volume"
                    if volume_repaired:
                        assert naver_row is not None
                        chosen["volume"] = float(naver_row["volume"])
                    repaired = False
                else:
                    assert naver_row is not None
                    chosen = {
                        field: float(naver_row[field]) * normalization_factor
                        for field in ("open", "high", "low", "close")
                    }
                    chosen.update(
                        {
                            "volume": float(naver_row["volume"]),
                            "raw_open": float(naver_row["open"]) * raw_normalization_factor,
                            "raw_high": float(naver_row["high"]) * raw_normalization_factor,
                            "raw_low": float(naver_row["low"]) * raw_normalization_factor,
                            "raw_close": float(naver_row["close"]) * raw_normalization_factor,
                            "adjustment_factor": (normalization_factor / raw_normalization_factor),
                        }
                    )
                    repaired = True
                    volume_repaired = True
                strict_rows.append(
                    {
                        "date": trading_date,
                        "ticker": security.ticker,
                        **chosen,
                        "name": security.name,
                        "market": security.market,
                        "source_symbol": security.yahoo_symbol,
                        "repaired_from_naver": repaired,
                        "volume_repaired_from_naver": volume_repaired,
                        "selected_source": selected_source,
                        "audit_grade": audit_grade,
                        "audit_flags": "|".join(sorted(set(flags))),
                        "quarantined": False,
                    }
                )

            if (
                yahoo_valid
                and naver_valid
                and np.isfinite(current_ratio)
                and np.isfinite(current_raw_ratio)
                and not price_quarantine
                and not quarantined
                and not regime_confirmed
            ):
                adjusted_ratio_history.append((trading_date, current_ratio))
                raw_ratio_history.append((trading_date, current_raw_ratio))

            audit_rows.append(
                {
                    "date": trading_date,
                    "ticker": security.ticker,
                    "yahoo_present": yahoo_present,
                    "naver_present": naver_present,
                    "yahoo_valid": yahoo_valid,
                    "naver_valid": naver_valid,
                    "yahoo_zero_flat": yahoo_zero_flat,
                    "naver_zero_flat": naver_zero_flat,
                    "corporate_action_segment": segment,
                    "corporate_action_boundary": action_boundary,
                    "normalization_factor": normalization_factor,
                    "raw_normalization_factor": raw_normalization_factor,
                    "normalization_reference_date": normalization_reference_date,
                    "normalization_observations": normalization_observations,
                    **differences,
                    "volume_diff_fraction": volume_difference,
                    "audit_grade": audit_grade,
                    "audit_flags": "|".join(sorted(set(flags))),
                    "selected_source": selected_source,
                    "quarantined": quarantined,
                }
            )
            if np.isfinite(current_factor) and current_factor > 0:
                previous_factor = current_factor

        return pd.DataFrame(strict_rows), pd.DataFrame(audit_rows)

    def _audit_and_reconcile(
        self,
        yahoo_flat: pd.DataFrame,
        naver_frames: dict[str, pd.DataFrame],
        universe: Universe,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        benchmark_naver = naver_frames[universe.benchmark.ticker]
        calendar_dates = pd.DatetimeIndex(
            pd.to_datetime(benchmark_naver["date"]).drop_duplicates()
        ).sort_values()
        yahoo_flat = yahoo_flat.copy()
        yahoo_flat["date"] = pd.to_datetime(yahoo_flat["date"]).dt.normalize()
        strict_frames: list[pd.DataFrame] = []
        audit_frames: list[pd.DataFrame] = []
        for security in universe.all_securities:
            yahoo = yahoo_flat.loc[yahoo_flat["ticker"] == security.ticker].copy()
            strict, audit = self._reconcile_ticker(
                security,
                yahoo,
                naver_frames[security.ticker],
                calendar_dates,
            )
            if not strict.empty:
                strict_frames.append(strict)
            if not audit.empty:
                audit_frames.append(audit)
        if not strict_frames or not audit_frames:
            raise MarketDataError("Dual-source reconciliation produced no rows")
        strict_flat = (
            pd.concat(strict_frames, ignore_index=True)
            .drop_duplicates(["date", "ticker"], keep="last")
            .sort_values(["date", "ticker"])
            .reset_index(drop=True)
        )
        audit_flat = (
            pd.concat(audit_frames, ignore_index=True)
            .drop_duplicates(["date", "ticker"], keep="last")
            .sort_values(["date", "ticker"])
            .reset_index(drop=True)
        )
        yahoo_dates = pd.DatetimeIndex(yahoo_flat["date"].drop_duplicates()).sort_values()
        yahoo_source_wide_missing = calendar_dates.difference(yahoo_dates)
        expected_tickers = sorted({security.ticker for security in universe.all_securities})
        expected_ticker_set = set(expected_tickers)
        strict_tickers_by_date = (
            strict_flat.groupby("date", observed=True)["ticker"]
            .agg(lambda values: set(values) & expected_ticker_set)
            .to_dict()
        )
        source_wide_coverage: list[dict[str, Any]] = []
        for trading_date in yahoo_source_wide_missing:
            recovered_ticker_set = strict_tickers_by_date.get(trading_date, set())
            recovered_tickers = sorted(recovered_ticker_set)
            recovered_count = len(recovered_tickers)
            expected_count = len(expected_tickers)
            if recovered_count == expected_count:
                recovery_status = "full"
            elif recovered_count > 0:
                recovery_status = "partial"
            else:
                recovery_status = "excluded"
            source_wide_coverage.append(
                {
                    "date": trading_date.date().isoformat(),
                    "status": recovery_status,
                    "expected_ticker_count": expected_count,
                    "recovered_ticker_count": recovered_count,
                    "coverage_fraction": (
                        recovered_count / expected_count if expected_count else 0.0
                    ),
                    "recovered_tickers": recovered_tickers,
                    "missing_tickers": sorted(
                        expected_ticker_set - recovered_ticker_set
                    ),
                }
            )
        self._excluded_source_wide_sessions = [
            row["date"]
            for row in source_wide_coverage
            if row["status"] == "excluded"
        ]
        grade_counts = {
            str(key): int(value) for key, value in audit_flat["audit_grade"].value_counts().items()
        }
        source_counts = {
            str(key): int(value)
            for key, value in audit_flat["selected_source"].dropna().value_counts().items()
        }
        stats: dict[str, Any] = {
            "audit_row_count": int(len(audit_flat)),
            "strict_row_count": int(len(strict_flat)),
            "audit_grade_counts": grade_counts,
            "selected_source_counts": source_counts,
            "quarantined_rows": int(audit_flat["quarantined"].sum()),
            "verified_overlap_rows": int((audit_flat["audit_grade"] == "A").sum()),
            "yahoo_zero_flat_rows": int(audit_flat["yahoo_zero_flat"].sum()),
            "naver_zero_flat_rows": int(audit_flat["naver_zero_flat"].sum()),
            "price_disagreement_rows": int(
                audit_flat["audit_flags"]
                .str.contains("price_source_disagreement", regex=False)
                .sum()
            ),
            "causal_naver_repair_rows": int(
                audit_flat["audit_flags"].str.contains("causal_naver_repair", regex=False).sum()
            ),
            "causal_ratio_regime_change_rows": int(
                audit_flat["audit_flags"]
                .str.contains("causal_ratio_regime_change", regex=False)
                .sum()
            ),
            "yahoo_source_wide_missing_sessions": [
                value.date().isoformat() for value in yahoo_source_wide_missing
            ],
            "recovered_source_wide_sessions": [
                row["date"]
                for row in source_wide_coverage
                if row["status"] == "full"
            ],
            "partially_recovered_source_wide_sessions": [
                row["date"]
                for row in source_wide_coverage
                if row["status"] == "partial"
            ],
            "excluded_source_wide_sessions": self._excluded_source_wide_sessions,
            "source_wide_session_coverage": source_wide_coverage,
        }
        return strict_flat, audit_flat, stats

    def fetch(
        self,
        universe: Universe,
        start: date,
        end: date | None = None,
        *,
        refresh: bool = False,
    ) -> FetchResult:
        resolved_end = end or date.today()
        securities = universe.all_securities
        universe_fingerprint = self._universe_fingerprint(universe)
        cache_name = f"ohlcv_{start.isoformat()}_{resolved_end.isoformat()}.parquet"
        cache_path = self.cache_dir / cache_name
        metadata_path = cache_path.with_suffix(".metadata.json")
        audit_path = cache_path.with_suffix(".source_audit.parquet")
        if cache_path.exists() and metadata_path.exists() and audit_path.exists() and not refresh:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                metadata.get("cache_schema_version") == self.cache_schema_version
                and metadata.get("universe_fingerprint") == universe_fingerprint
                and metadata.get("source_audit_config")
                == asdict(self.audit_config)
            ):
                self._verify_cached_artifacts(
                    metadata,
                    metadata_path=metadata_path,
                    cache_path=cache_path,
                    audit_path=audit_path,
                )
                self._excluded_source_wide_sessions = list(
                    metadata.get("excluded_source_wide_sessions", [])
                )
                cached = pd.read_parquet(cache_path)
                cached["date"] = pd.to_datetime(cached["date"])
                bars = cached.set_index(["date", "ticker"]).sort_index()
                return FetchResult(
                    bars=bars,
                    cache_path=cache_path,
                    metadata_path=metadata_path,
                    audit_path=audit_path,
                )

        self._excluded_source_wide_sessions = []
        with self._action_lock:
            self._corporate_action_dates = {}
        with self._snapshot_lock:
            self._raw_snapshot_records = {}
        frames: list[pd.DataFrame] = []
        failures: list[str] = []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(securities))) as executor:
            futures = {
                executor.submit(self._fetch_one, security, start, resolved_end): security
                for security in securities
            }
            for future in as_completed(futures):
                security = futures[future]
                try:
                    frames.append(future.result())
                except Exception as exc:  # collected to return one actionable error
                    failures.append(f"{security.ticker} ({security.name}): {exc}")
        if failures:
            raise MarketDataError("Failed to fetch one or more securities:\n" + "\n".join(failures))
        if not frames:
            raise MarketDataError("No market data was fetched")

        yahoo_flat = pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"])
        naver_frames = self._fetch_all_naver(securities, start, resolved_end)
        flat, audit, audit_stats = self._audit_and_reconcile(
            yahoo_flat,
            naver_frames,
            universe,
        )
        flat.to_parquet(cache_path, index=False)
        audit.to_parquet(audit_path, index=False)
        artifacts = {
            "bars": self._artifact_record(
                cache_path,
                metadata_directory=metadata_path.parent,
            ),
            "source_audit": self._artifact_record(
                audit_path,
                metadata_directory=metadata_path.parent,
            ),
        }
        with self._snapshot_lock:
            raw_snapshots = sorted(
                self._raw_snapshot_records.values(),
                key=lambda record: (
                    str(record["provider"]),
                    str(record["ticker"]),
                    str(record["sha256"]),
                ),
            )
        metadata: dict[str, Any] = {
            "cache_schema_version": self.cache_schema_version,
            "universe_fingerprint": universe_fingerprint,
            "provider": (
                "Yahoo Finance chart API causally cross-validated against full Naver OHLCV overlap"
            ),
            "purpose": "research-only baseline; not an official point-in-time KRX master",
            "requested_start": start.isoformat(),
            "requested_end": resolved_end.isoformat(),
            "observed_start": flat["date"].min().date().isoformat(),
            "observed_end": flat["date"].max().date().isoformat(),
            "fetched_at_utc": datetime.now(UTC).isoformat(),
            "row_count": int(len(flat)),
            "tickers": sorted(flat["ticker"].unique().tolist()),
            "adjustment": (
                "Yahoo adjusted OHLC is retained with raw OHLC. Naver repairs use "
                "only prior same-segment Yahoo/Naver close ratios; current and "
                "future rows never calibrate their own values."
            ),
            "repaired_from_naver_rows": int(flat["repaired_from_naver"].sum()),
            "volume_repaired_from_naver_rows": int(flat["volume_repaired_from_naver"].sum()),
            "unresolved_raw_close_rows": int(flat["raw_close"].isna().sum()),
            "excluded_source_wide_sessions": self._excluded_source_wide_sessions,
            "source_audit_path": audit_path.as_posix(),
            "source_audit_config": asdict(self.audit_config),
            "source_audit": audit_stats,
            "artifact_path_base": "metadata_directory",
            "artifacts": artifacts,
            "raw_snapshots": raw_snapshots,
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        bars = flat.set_index(["date", "ticker"]).sort_index()
        return FetchResult(
            bars=bars,
            cache_path=cache_path,
            metadata_path=metadata_path,
            audit_path=audit_path,
        )
