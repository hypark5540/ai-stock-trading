from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from krx_ai_trader.config import Security, Universe
from krx_ai_trader.data.krx_openapi import (
    KrxOpenApiDailyProvider,
    KrxOpenApiError,
)


def _universe() -> Universe:
    stock = Security("005930", "삼성전자", "KOSPI", "005930.KS")
    benchmark = Security(
        "069500",
        "KODEX 200",
        "KOSPI",
        "069500.KS",
        "ETF",
    )
    return Universe(securities=(stock,), benchmark=benchmark)


def _payload(close: str = "70,500") -> dict[str, object]:
    return {
        "OutBlock_1": [
            {
                "BAS_DD": "20260716",
                "ISU_CD": "005930",
                "TDD_OPNPRC": "70,000",
                "TDD_HGPRC": "71,000",
                "TDD_LWPRC": "69,500",
                "TDD_CLSPRC": close,
                "ACC_TRDVOL": "12,345",
            }
        ]
    }


class _Response:
    status_code = 200

    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self.payload


class _Session:
    def __init__(self, *payloads: dict[str, object]) -> None:
        self.responses = [_Response(payload) for payload in payloads]
        self.calls: list[dict[str, Any]] = []

    def get(self, _url: str, **kwargs: Any) -> _Response:
        self.calls.append(kwargs)
        return self.responses.pop(0)


def test_krx_provider_requires_an_approved_key(tmp_path: object) -> None:
    provider = KrxOpenApiDailyProvider(cache_dir=tmp_path, auth_key=None)
    provider.auth_key = None

    with pytest.raises(KrxOpenApiError, match="KRX_OPENAPI_AUTH_KEY"):
        provider.fetch(
            _universe(),
            date(2026, 7, 16),
            date(2026, 7, 16),
        )


def test_krx_provider_parses_official_daily_snapshots(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = KrxOpenApiDailyProvider(
        cache_dir=tmp_path,
        auth_key="test-only",
        request_interval_seconds=0,
    )

    def snapshot(
        _session: object,
        market: str,
        trading_date: date,
        *,
        refresh: bool,
    ) -> tuple[dict[str, object], dict[str, str], Path]:
        del refresh
        ticker = "069500" if market == "ETF" else "005930"
        payload: dict[str, object] = {
            "OutBlock_1": [
                {
                    "BAS_DD": f"{trading_date:%Y%m%d}",
                    "ISU_CD": ticker,
                    "TDD_OPNPRC": "70,000",
                    "TDD_HGPRC": "71,000",
                    "TDD_LWPRC": "69,500",
                    "TDD_CLSPRC": "70,500",
                    "ACC_TRDVOL": "12,345",
                }
            ]
        }
        raw_path = (
            provider.raw_cache_dir
            / market.lower()
            / f"{trading_date:%Y%m%d}"
            / f"{market}-digest.json"
        )
        return (
            payload,
            {
                "endpoint": provider.endpoints[market],
                "sha256": f"{market}-digest",
            },
            raw_path,
        )

    monkeypatch.setattr(provider, "_request_snapshot", snapshot)

    result = provider.fetch(
        _universe(),
        date(2026, 7, 16),
        date(2026, 7, 16),
    )

    assert len(result.bars) == 2
    assert result.bars.loc[("2026-07-16", "005930"), "close"] == 70_500
    assert result.bars.loc[("2026-07-16", "069500"), "volume"] == 12_345
    assert result.manifest_path.exists()
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert {
        item["raw_cache_path"] for item in manifest["raw_snapshots"]
    } == {
        str(
            (
                provider.raw_cache_dir
                / market.lower()
                / "20260716"
                / f"{market}-digest.json"
            ).resolve()
        )
        for market in ("ETF", "KOSPI")
    }


def test_refresh_preserves_changed_content_addressed_versions(
    tmp_path: Path,
) -> None:
    provider = KrxOpenApiDailyProvider(
        cache_dir=tmp_path,
        auth_key="secret-must-not-be-cached",
        request_interval_seconds=0,
    )
    session = _Session(_payload(), _payload(close="70,600"))
    trading_date = date(2026, 7, 16)

    first_payload, first_envelope, first_path = provider._request_snapshot(
        session,
        "KOSPI",
        trading_date,
        refresh=True,
    )
    second_payload, second_envelope, second_path = provider._request_snapshot(
        session,
        "KOSPI",
        trading_date,
        refresh=True,
    )

    assert first_payload != second_payload
    assert first_envelope["sha256"] != second_envelope["sha256"]
    assert first_path != second_path
    assert first_path.exists()
    assert second_path.exists()
    assert len(list(first_path.parent.glob("*.json"))) == 2
    assert first_path.stem == first_envelope["sha256"]
    assert second_path.stem == second_envelope["sha256"]
    assert all(
        "secret-must-not-be-cached"
        not in path.read_text(encoding="utf-8")
        for path in first_path.parent.glob("*.json")
    )


def test_refresh_reuses_same_content_and_validates_cached_digest(
    tmp_path: Path,
) -> None:
    provider = KrxOpenApiDailyProvider(
        cache_dir=tmp_path,
        auth_key="test-only",
        request_interval_seconds=0,
    )
    payload = _payload()
    session = _Session(payload, payload)
    trading_date = date(2026, 7, 16)

    _, first_envelope, first_path = provider._request_snapshot(
        session,
        "KOSPI",
        trading_date,
        refresh=True,
    )
    original_bytes = first_path.read_bytes()
    _, second_envelope, second_path = provider._request_snapshot(
        session,
        "KOSPI",
        trading_date,
        refresh=True,
    )

    assert first_path == second_path
    assert first_envelope == second_envelope
    assert first_path.read_bytes() == original_bytes
    assert len(list(first_path.parent.glob("*.json"))) == 1
    expected_digest = hashlib.sha256(
        provider._encoded_payload(payload)
    ).hexdigest()
    assert first_path.stem == expected_digest

    cached_payload, cached_envelope, cached_path = (
        provider._request_snapshot(
            _Session(),
            "KOSPI",
            trading_date,
            refresh=False,
        )
    )
    assert cached_payload == payload
    assert cached_envelope == first_envelope
    assert cached_path == first_path

    corrupted = json.loads(first_path.read_text(encoding="utf-8"))
    corrupted["payload"]["OutBlock_1"][0]["TDD_CLSPRC"] = "1"
    first_path.write_text(
        json.dumps(corrupted, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(KrxOpenApiError, match="digest mismatch"):
        provider._request_snapshot(
            _Session(),
            "KOSPI",
            trading_date,
            refresh=False,
        )
