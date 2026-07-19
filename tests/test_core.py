from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from krx_ai_trader.backtest import BacktestEngine, KoreaCostModel
from krx_ai_trader.config import (
    CostConfig,
    MLConfig,
    PortfolioConfig,
    Security,
    TaxRateWindow,
    Universe,
)
from krx_ai_trader.data.provider import MarketDataError, YahooChartProvider
from krx_ai_trader.data.quality import validate_bars
from krx_ai_trader.execution import (
    AmbiguousSubmissionError,
    Fill,
    KISPaperClient,
    OrderIntent,
    OrderSide,
    OrderStatus,
    PaperLedger,
    SubmissionState,
)
from krx_ai_trader.features import (
    add_forward_labels,
    add_weekly_rebalance_labels,
    build_feature_panel,
    weekly_decision_dates,
)
from krx_ai_trader.ml import WalkForwardTrainer, ml_meta_weights
from krx_ai_trader.risk import PreTradeRiskGate, RiskState


def _cost_config(*, common_bps: float = 0.0) -> CostConfig:
    return CostConfig(
        commission_bps_each_side=common_bps,
        slippage_bps_each_side=0.0,
        sell_tax_schedule=(TaxRateWindow(date(1900, 1, 1), None, 0.0, 0.0),),
    )


def _portfolio() -> PortfolioConfig:
    return PortfolioConfig(
        max_gross_exposure=1.0,
        max_position_weight=1.0,
        max_positions=1,
        max_adv_participation=1.0,
    )


def _bars(opens: list[float], ticker: str = "005930") -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-02", periods=len(opens), name="date")
    values = np.asarray(opens, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "open": values,
            "high": values * 1.01,
            "low": values * 0.99,
            "close": values,
            "volume": 1_000_000.0,
        }
    ).set_index(["date", "ticker"])


def test_close_signal_first_earns_return_after_next_open() -> None:
    bars = _bars([100, 100, 110, 121])
    dates = bars.index.get_level_values("date").unique()
    signal = pd.DataFrame({"005930": [1.0, 1.0, 1.0, 1.0]}, index=dates)
    engine = BacktestEngine(
        _portfolio(),
        KoreaCostModel(_cost_config()),
        initial_capital_krw=1_000_000,
        market_by_ticker={"005930": "KOSPI"},
    )

    result = engine.run("test", bars, signal, ["005930"])

    assert result.daily.loc[dates[1], "net_return"] == pytest.approx(0.0)
    assert result.daily.loc[dates[2], "net_return"] == pytest.approx(0.10)
    assert result.trades.iloc[0]["trade_date"] == dates[1]


def test_locked_limit_up_blocks_a_new_buy() -> None:
    bars = _bars([100, 130, 130])
    dates = bars.index.get_level_values("date").unique()
    bars.loc[(dates[1], "005930"), ["high", "low", "close"]] = 130.0
    signal = pd.DataFrame({"005930": [1.0, 1.0, 1.0]}, index=dates)
    engine = BacktestEngine(
        _portfolio(),
        KoreaCostModel(_cost_config()),
        initial_capital_krw=1_000_000,
        market_by_ticker={"005930": "KOSPI"},
    )

    result = engine.run("test", bars, signal, ["005930"])

    assert result.executed_weights.loc[dates[1], "005930"] == 0.0
    assert result.trades.empty


def test_blocked_target_is_retried_on_the_next_open() -> None:
    bars = _bars([100, 130, 130, 143])
    dates = bars.index.get_level_values("date").unique()
    bars.loc[(dates[1], "005930"), ["high", "low", "close"]] = 130.0
    signal = pd.DataFrame({"005930": [1.0] * len(dates)}, index=dates)
    engine = BacktestEngine(
        _portfolio(),
        KoreaCostModel(_cost_config()),
        initial_capital_krw=1_000_000,
        market_by_ticker={"005930": "KOSPI"},
    )

    result = engine.run("test", bars, signal, ["005930"])

    assert result.executed_weights.loc[dates[1], "005930"] == 0.0
    assert result.executed_weights.loc[dates[2], "005930"] == pytest.approx(1.0)
    assert result.trades.iloc[0]["trade_date"] == dates[2]


def test_open_capacity_uses_only_prior_session_adv() -> None:
    bars = _bars([100, 100, 100, 100])
    dates = bars.index.get_level_values("date").unique()
    bars.loc[(dates[0], "005930"), "volume"] = 1.0
    bars.loc[(dates[1], "005930"), "volume"] = 1_000_000.0
    signal = pd.DataFrame({"005930": [1.0] * len(dates)}, index=dates)
    portfolio = PortfolioConfig(
        max_gross_exposure=1.0,
        max_position_weight=1.0,
        max_positions=1,
        max_adv_participation=1.0,
    )
    engine = BacktestEngine(
        portfolio,
        KoreaCostModel(_cost_config()),
        initial_capital_krw=1_000_000,
        market_by_ticker={"005930": "KOSPI"},
    )

    result = engine.run("test", bars, signal, ["005930"])

    assert result.executed_weights.loc[dates[1], "005930"] == pytest.approx(0.0001)


def test_engine_enforces_maximum_position_count() -> None:
    tickers = ["A", "B", "C"]
    frames = [_bars([100, 100, 100], ticker).reset_index() for ticker in tickers]
    bars = pd.concat(frames).set_index(["date", "ticker"]).sort_index()
    dates = bars.index.get_level_values("date").unique()
    signal = pd.DataFrame(0.4, index=dates, columns=tickers)
    signal.columns.name = "ticker"
    portfolio = PortfolioConfig(
        max_gross_exposure=1.0,
        max_position_weight=0.5,
        max_positions=2,
        max_adv_participation=1.0,
    )
    engine = BacktestEngine(
        portfolio,
        KoreaCostModel(_cost_config()),
        initial_capital_krw=1_000_000,
        market_by_ticker={ticker: "KOSPI" for ticker in tickers},
    )

    result = engine.run("test", bars, signal, tickers)

    first_execution = result.executed_weights.loc[dates[1]]
    assert int((first_execution > 0).sum()) == 2
    assert set(first_execution.loc[first_execution > 0].index) == {"A", "B"}
    assert first_execution.sum() == pytest.approx(1.0)


def test_fully_invested_target_reserves_cash_for_buy_costs() -> None:
    bars = _bars([100, 100, 100, 100])
    dates = bars.index.get_level_values("date").unique()
    signal = pd.DataFrame({"005930": [1.0] * len(dates)}, index=dates)
    engine = BacktestEngine(
        _portfolio(),
        KoreaCostModel(_cost_config(common_bps=10.0)),
        initial_capital_krw=1_000_000,
        market_by_ticker={"005930": "KOSPI"},
    )

    result = engine.run("test", bars, signal, ["005930"])

    assert result.executed_weights.loc[dates[1], "005930"] < 1.0
    assert (result.executed_weights.sum(axis=1) <= 1.0 + 1e-12).all()


def test_blocked_rotation_cannot_exceed_position_count() -> None:
    tickers = ["A", "B", "C", "D"]
    dates = pd.bdate_range("2026-01-02", periods=5, name="date")
    records: list[dict[str, object]] = []
    for ticker in tickers:
        for index, trading_date in enumerate(dates):
            price = 70.0 if ticker in {"A", "B"} and index >= 2 else 100.0
            records.append(
                {
                    "date": trading_date,
                    "ticker": ticker,
                    "open": price,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price,
                    "volume": 1_000_000.0,
                }
            )
    bars = pd.DataFrame(records).set_index(["date", "ticker"]).sort_index()
    signal = pd.DataFrame(0.0, index=dates, columns=tickers)
    signal.loc[dates[0], ["A", "B"]] = 0.5
    signal.loc[dates[1] :, ["C", "D"]] = 0.5
    portfolio = PortfolioConfig(
        max_gross_exposure=1.0,
        max_position_weight=0.5,
        max_positions=2,
        max_adv_participation=1.0,
    )
    engine = BacktestEngine(
        portfolio,
        KoreaCostModel(_cost_config()),
        initial_capital_krw=1_000_000,
        market_by_ticker={ticker: "KOSPI" for ticker in tickers},
    )

    result = engine.run("rotation", bars, signal, tickers)

    transition = result.executed_weights.loc[dates[2]]
    assert set(transition.loc[transition > 1e-8].index) == {"A", "B"}
    assert (result.executed_weights.gt(1e-8).sum(axis=1) <= 2).all()


def test_drifted_overweight_position_is_trimmed_at_next_open() -> None:
    bars = _bars([100, 100, 200, 200, 200])
    dates = bars.index.get_level_values("date").unique()
    signal = pd.DataFrame({"005930": [0.2] * len(dates)}, index=dates)
    portfolio = PortfolioConfig(
        max_gross_exposure=0.9,
        max_position_weight=0.2,
        max_positions=5,
        max_adv_participation=1.0,
    )
    engine = BacktestEngine(
        portfolio,
        KoreaCostModel(_cost_config()),
        initial_capital_krw=1_000_000,
        market_by_ticker={"005930": "KOSPI"},
    )

    result = engine.run("drift", bars, signal, ["005930"])

    assert result.executed_weights.loc[dates[2], "005930"] == pytest.approx(0.2)
    assert not result.daily["risk_limit_breach"].any()
    assert (result.trades.loc[result.trades["trade_date"] == dates[2], "side"] == "sell").all()


def test_effective_date_tax_schedule() -> None:
    config = CostConfig(
        commission_bps_each_side=1.5,
        slippage_bps_each_side=5.0,
        sell_tax_schedule=(
            TaxRateWindow(date(2025, 1, 1), date(2025, 12, 31), 15.0, 15.0),
            TaxRateWindow(date(2026, 1, 1), None, 20.0, 20.0),
        ),
    )
    costs = KoreaCostModel(config)

    assert costs.sell_tax_bps(pd.Timestamp("2025-06-01"), "KOSPI") == 15.0
    assert costs.sell_tax_bps(pd.Timestamp("2026-06-01"), "KOSDAQ") == 20.0
    assert costs.sell_tax_bps(pd.Timestamp("2026-06-01"), "ETF") == 0.0


def test_data_quality_detects_duplicate_grain() -> None:
    bars = _bars([100, 101, 102])
    duplicated = pd.concat([bars, bars.iloc[[0]]])

    report = validate_bars(duplicated, ["005930"], min_rows_per_ticker=1)

    assert report.blocking
    assert report.duplicate_keys == 1


def test_data_quality_detects_an_internal_market_session_gap() -> None:
    tickers = ["005930", "000660", "035420", "035720", "051910"]
    frames = [
        _bars([100 + offset, 101 + offset, 102 + offset, 103 + offset], ticker).reset_index()
        for offset, ticker in enumerate(tickers)
    ]
    frames[1] = frames[1].drop(index=1)
    bars = pd.concat(frames).set_index(["date", "ticker"]).sort_index()

    report = validate_bars(
        bars,
        tickers,
        min_rows_per_ticker=1,
    )

    assert report.blocking
    assert any(
        issue.check == "internal_session_completeness" and issue.ticker == "000660"
        for issue in report.issues
    )


def test_naver_adjusted_price_uses_only_prior_overlap() -> None:
    dates = pd.bdate_range("2022-05-02", periods=5)
    naver = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates)
    yahoo = pd.Series(
        [90.0, 90.9, 91.8, 52.0],
        index=dates[[0, 1, 2, 4]],
    )

    scale = YahooChartProvider._naver_adjusted_scales(
        naver,
        yahoo,
        pd.DatetimeIndex([dates[3]]),
    ).iloc[0]
    repaired_adjusted_close = naver.loc[dates[3]] * scale

    assert scale == pytest.approx(0.9)
    assert repaired_adjusted_close == pytest.approx(92.7)


def test_naver_adjusted_scale_requires_three_prior_overlaps() -> None:
    dates = pd.bdate_range("2026-01-02", periods=4)
    naver = pd.Series([100.0, 101.0, 102.0, 103.0], index=dates)
    yahoo = pd.Series([90.0, 90.9], index=dates[:2])

    with pytest.raises(MarketDataError, match="Insufficient prior"):
        YahooChartProvider._naver_adjusted_scales(
            naver,
            yahoo,
            pd.DatetimeIndex([dates[3]]),
        )


def test_raw_close_inference_does_not_consult_following_factor() -> None:
    dates = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"])
    factors = pd.Series([0.90, 0.80], index=dates[[0, 2]])

    resolved = YahooChartProvider._guarded_prior_values(
        factors,
        pd.DatetimeIndex([dates[1]]),
        value_name="Yahoo adjustment factor",
    )

    assert resolved.iloc[0] == pytest.approx(0.90)


def test_explicit_corporate_action_never_uses_following_yahoo_factor() -> None:
    dates = pd.to_datetime(["2024-10-29", "2024-10-30", "2024-10-31"])
    factors = pd.Series([0.969199, 0.972534], index=dates[[0, 2]])

    resolved = YahooChartProvider._guarded_prior_values(
        factors,
        pd.DatetimeIndex([dates[1]]),
        value_name="Yahoo adjustment factor",
        allow_unresolved=True,
        corporate_action_dates={dates[1]},
    )

    assert pd.isna(resolved.iloc[0])


def test_provider_clips_yahoo_rows_to_requested_end(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = date(2026, 1, 2)
    end = date(2026, 1, 5)
    timestamps = [
        int(pd.Timestamp(value, tz="Asia/Seoul").tz_convert("UTC").timestamp())
        for value in ("2026-01-02", "2026-01-05", "2026-01-06")
    ]

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "chart": {
                    "result": [
                        {
                            "timestamp": timestamps,
                            "indicators": {
                                "quote": [
                                    {
                                        "open": [100, 101, 102],
                                        "high": [101, 102, 103],
                                        "low": [99, 100, 101],
                                        "close": [100, 101, 102],
                                        "volume": [1_000, 1_000, 1_000],
                                    }
                                ],
                                "adjclose": [{"adjclose": [100, 101, 102]}],
                            },
                            "events": {},
                        }
                    ],
                    "error": None,
                }
            }

    class Session:
        def __enter__(self) -> Session:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def get(self, *args: object, **kwargs: object) -> Response:
            return Response()

    monkeypatch.setattr(
        YahooChartProvider,
        "_session",
        staticmethod(lambda: Session()),
    )
    provider = YahooChartProvider(cache_dir=tmp_path)
    security = Security("005930", "삼성전자", "KOSPI", "005930.KS")

    frame = provider._fetch_one(security, start, end)

    assert frame["date"].max() == pd.Timestamp(end)
    assert len(frame) == 2


def test_cache_fingerprint_invalidates_changed_universe(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = date(2026, 1, 2)
    end = date(2026, 1, 5)
    security = Security("069500", "KODEX 200", "KOSPI", "069500.KS", "ETF")
    universe = Universe(securities=(), benchmark=security)
    provider = YahooChartProvider(cache_dir=tmp_path, max_workers=1)
    cache = tmp_path / f"ohlcv_{start.isoformat()}_{end.isoformat()}.parquet"
    metadata = cache.with_suffix(".metadata.json")
    frame = pd.DataFrame(
        {
            "date": [pd.Timestamp(start)],
            "ticker": [security.ticker],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1_000.0],
            "raw_open": [100.0],
            "raw_high": [101.0],
            "raw_low": [99.0],
            "raw_close": [100.0],
            "adjustment_factor": [1.0],
            "name": [security.name],
            "market": [security.market],
            "source_symbol": [security.yahoo_symbol],
            "repaired_from_naver": [False],
        }
    )
    frame.to_parquet(cache, index=False)
    metadata.write_text(
        '{"cache_schema_version": 5, "universe_fingerprint": "stale"}',
        encoding="utf-8",
    )
    fetches = 0

    def fake_fetch_one(
        requested: Security,
        requested_start: date,
        requested_end: date,
    ) -> pd.DataFrame:
        nonlocal fetches
        fetches += 1
        assert requested == security
        assert requested_start == start
        assert requested_end == end
        return frame.copy()

    monkeypatch.setattr(provider, "_fetch_one", fake_fetch_one)

    naver = pd.DataFrame(
        {
            "date": [pd.Timestamp(start)],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1_000.0],
        }
    )
    monkeypatch.setattr(
        provider,
        "_fetch_all_naver",
        lambda *args: {security.ticker: naver.copy()},
    )

    result = provider.fetch(universe, start, end)
    refreshed_metadata = json.loads(metadata.read_text(encoding="utf-8"))

    assert fetches == 1
    assert (
        refreshed_metadata["cache_schema_version"]
        == provider.cache_schema_version
    )
    assert refreshed_metadata["universe_fingerprint"] != "stale"
    assert result.audit_path is not None
    assert result.audit_path.exists()
    assert {"raw_open", "raw_high", "raw_low", "raw_close"}.issubset(result.bars.columns)
    assert refreshed_metadata["source_audit"]["audit_row_count"] == 1


def _dual_source_frames(
    dates: pd.DatetimeIndex,
    *,
    yahoo_raw_close: list[float],
    naver_close: list[float],
    adjustment_factor: list[float] | None = None,
    yahoo_volume: list[float] | None = None,
    naver_volume: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    factors = np.asarray(
        adjustment_factor or [0.9] * len(dates),
        dtype=float,
    )
    yahoo_close = np.asarray(yahoo_raw_close, dtype=float)
    naver_values = np.asarray(naver_close, dtype=float)
    yahoo_volumes = np.asarray(
        yahoo_volume or [1_000.0] * len(dates),
        dtype=float,
    )
    naver_volumes = np.asarray(
        naver_volume or [1_000.0] * len(dates),
        dtype=float,
    )
    yahoo = pd.DataFrame(
        {
            "date": dates,
            "open": yahoo_close * factors,
            "high": yahoo_close * 1.01 * factors,
            "low": yahoo_close * 0.99 * factors,
            "close": yahoo_close * factors,
            "volume": yahoo_volumes,
            "raw_open": yahoo_close,
            "raw_high": yahoo_close * 1.01,
            "raw_low": yahoo_close * 0.99,
            "raw_close": yahoo_close,
            "adjustment_factor": factors,
        }
    )
    naver = pd.DataFrame(
        {
            "date": dates,
            "open": naver_values,
            "high": naver_values * 1.01,
            "low": naver_values * 0.99,
            "close": naver_values,
            "volume": naver_volumes,
        }
    )
    return yahoo, naver


def test_zero_flat_yahoo_row_is_causally_repaired_from_naver(
    tmp_path: object,
) -> None:
    dates = pd.bdate_range("2026-01-02", periods=4)
    yahoo, naver = _dual_source_frames(
        dates,
        yahoo_raw_close=[100.0, 101.0, 102.0, 102.0],
        naver_close=[100.0, 101.0, 102.0, 103.0],
    )
    yahoo.loc[3, ["raw_open", "raw_high", "raw_low", "raw_close"]] = 102.0
    yahoo.loc[3, ["open", "high", "low", "close"]] = 91.8
    yahoo.loc[3, "volume"] = 0.0
    provider = YahooChartProvider(cache_dir=tmp_path)
    security = Security("005930", "삼성전자", "KOSPI", "005930.KS")

    strict, audit = provider._reconcile_ticker(
        security,
        yahoo,
        naver,
        dates,
    )

    repaired = strict.loc[strict["date"] == dates[3]].iloc[0]
    audited = audit.loc[audit["date"] == dates[3]].iloc[0]
    assert repaired["selected_source"] == "naver"
    assert repaired["raw_close"] == pytest.approx(103.0)
    assert repaired["close"] == pytest.approx(92.7)
    assert repaired["adjustment_factor"] == pytest.approx(0.9)
    assert bool(audited["quarantined"]) is False


def test_source_wide_yahoo_gap_is_recovered_from_full_naver_union(
    tmp_path: object,
) -> None:
    dates = pd.bdate_range("2026-01-02", periods=4)
    yahoo, naver = _dual_source_frames(
        dates,
        yahoo_raw_close=[100.0, 101.0, 102.0, 103.0],
        naver_close=[100.0, 101.0, 102.0, 103.0],
    )
    security = Security(
        "069500",
        "KODEX 200",
        "KOSPI",
        "069500.KS",
        "ETF",
    )
    yahoo["ticker"] = security.ticker
    provider = YahooChartProvider(cache_dir=tmp_path)
    strict, audit, stats = provider._audit_and_reconcile(
        yahoo.iloc[:3],
        {security.ticker: naver},
        Universe(securities=(), benchmark=security),
    )

    recovered = strict.loc[strict["date"] == dates[3]].iloc[0]
    assert recovered["selected_source"] == "naver"
    assert recovered["raw_close"] == pytest.approx(103.0)
    assert stats["yahoo_source_wide_missing_sessions"] == [dates[3].date().isoformat()]
    assert stats["recovered_source_wide_sessions"] == [dates[3].date().isoformat()]
    assert len(audit) == 4


def test_both_zero_flat_rows_are_removed_from_strict_bars(
    tmp_path: object,
) -> None:
    dates = pd.bdate_range("2026-01-02", periods=4)
    yahoo, naver = _dual_source_frames(
        dates,
        yahoo_raw_close=[100.0, 101.0, 102.0, 102.0],
        naver_close=[100.0, 101.0, 102.0, 102.0],
    )
    yahoo.loc[3, ["raw_open", "raw_high", "raw_low", "raw_close"]] = 102.0
    yahoo.loc[3, ["open", "high", "low", "close"]] = 91.8
    yahoo.loc[3, "volume"] = 0.0
    naver.loc[3, ["open", "high", "low", "close"]] = 102.0
    naver.loc[3, "volume"] = 0.0
    provider = YahooChartProvider(cache_dir=tmp_path)
    security = Security("005930", "삼성전자", "KOSPI", "005930.KS")

    strict, audit = provider._reconcile_ticker(
        security,
        yahoo,
        naver,
        dates,
    )

    assert dates[3] not in set(strict["date"])
    quarantined = audit.loc[audit["date"] == dates[3]].iloc[0]
    assert quarantined["audit_grade"] == "Q"
    assert bool(quarantined["quarantined"]) is True


def test_price_source_disagreement_is_quarantined(
    tmp_path: object,
) -> None:
    dates = pd.bdate_range("2026-01-02", periods=4)
    yahoo, naver = _dual_source_frames(
        dates,
        yahoo_raw_close=[100.0, 101.0, 102.0, 130.0],
        naver_close=[100.0, 101.0, 102.0, 103.0],
    )
    provider = YahooChartProvider(cache_dir=tmp_path)
    security = Security("005930", "삼성전자", "KOSPI", "005930.KS")

    strict, audit = provider._reconcile_ticker(
        security,
        yahoo,
        naver,
        dates,
    )

    assert dates[3] not in set(strict["date"])
    quarantined = audit.loc[audit["date"] == dates[3]].iloc[0]
    assert quarantined["audit_grade"] == "Q"
    assert "price_source_disagreement" in quarantined["audit_flags"]


def test_persistent_ratio_shift_confirms_new_segment_causally(
    tmp_path: object,
) -> None:
    dates = pd.bdate_range("2026-01-02", periods=7)
    naver_values = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0]
    yahoo_values = [
        *naver_values[:3],
        *(value * 1.02 for value in naver_values[3:]),
    ]
    yahoo, naver = _dual_source_frames(
        dates,
        yahoo_raw_close=yahoo_values,
        naver_close=naver_values,
    )
    provider = YahooChartProvider(cache_dir=tmp_path)
    security = Security("006400", "삼성SDI", "KOSPI", "006400.KS")

    strict, audit = provider._reconcile_ticker(
        security,
        yahoo,
        naver,
        dates,
    )

    first_shift = audit.loc[audit["date"] == dates[3]].iloc[0]
    second_shift = audit.loc[audit["date"] == dates[4]].iloc[0]
    confirmed = audit.loc[audit["date"] == dates[5]].iloc[0]
    verified_after = audit.loc[audit["date"] == dates[6]].iloc[0]
    assert first_shift["audit_grade"] == "Q"
    assert second_shift["audit_grade"] == "Q"
    assert confirmed["audit_grade"] == "B"
    assert "causal_ratio_regime_change" in confirmed["audit_flags"]
    assert confirmed["corporate_action_segment"] == 1
    assert verified_after["audit_grade"] == "A"
    assert dates[3] not in set(strict["date"])
    assert dates[4] not in set(strict["date"])
    assert dates[5] in set(strict["date"])


def test_naver_repair_preserves_independent_raw_scale(
    tmp_path: object,
) -> None:
    dates = pd.bdate_range("2026-01-02", periods=4)
    yahoo, naver = _dual_source_frames(
        dates,
        yahoo_raw_close=[110.0, 111.1, 112.2, np.nan],
        naver_close=[100.0, 101.0, 102.0, 103.0],
        adjustment_factor=[0.8] * 4,
    )
    provider = YahooChartProvider(cache_dir=tmp_path)
    security = Security("005930", "삼성전자", "KOSPI", "005930.KS")

    strict, _ = provider._reconcile_ticker(
        security,
        yahoo,
        naver,
        dates,
    )

    repaired = strict.loc[strict["date"] == dates[3]].iloc[0]
    assert repaired["raw_close"] == pytest.approx(113.3)
    assert repaired["close"] == pytest.approx(90.64)
    assert repaired["adjustment_factor"] == pytest.approx(0.8)


def test_large_volume_disagreement_uses_naver_volume_hybrid(
    tmp_path: object,
) -> None:
    dates = pd.bdate_range("2026-01-02", periods=4)
    yahoo, naver = _dual_source_frames(
        dates,
        yahoo_raw_close=[100.0, 101.0, 102.0, 103.0],
        naver_close=[100.0, 101.0, 102.0, 103.0],
        yahoo_volume=[1_000.0] * 4,
        naver_volume=[1_000.0, 1_000.0, 1_000.0, 2_000.0],
    )
    provider = YahooChartProvider(cache_dir=tmp_path)
    security = Security("005930", "삼성전자", "KOSPI", "005930.KS")

    strict, _ = provider._reconcile_ticker(
        security,
        yahoo,
        naver,
        dates,
    )

    hybrid = strict.loc[strict["date"] == dates[3]].iloc[0]
    assert hybrid["selected_source"] == "hybrid_yahoo_price_naver_volume"
    assert hybrid["audit_grade"] == "B"
    assert hybrid["volume"] == pytest.approx(2_000.0)
    assert hybrid["raw_close"] == pytest.approx(103.0)


def test_source_audit_is_prefix_invariant(
    tmp_path: object,
) -> None:
    dates = pd.bdate_range("2026-01-02", periods=6)
    yahoo, naver = _dual_source_frames(
        dates,
        yahoo_raw_close=[100.0, 101.0, 102.0, 103.0, 104.0, 250.0],
        naver_close=[100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
    )
    provider = YahooChartProvider(cache_dir=tmp_path)
    security = Security("005930", "삼성전자", "KOSPI", "005930.KS")

    strict_prefix, audit_prefix = provider._reconcile_ticker(
        security,
        yahoo.iloc[:5],
        naver.iloc[:5],
        dates[:5],
    )
    strict_full, audit_full = provider._reconcile_ticker(
        security,
        yahoo,
        naver,
        dates,
    )

    pdt.assert_frame_equal(
        strict_prefix.reset_index(drop=True),
        strict_full.loc[strict_full["date"] <= dates[4]].reset_index(drop=True),
    )
    pdt.assert_frame_equal(
        audit_prefix.reset_index(drop=True),
        audit_full.loc[audit_full["date"] <= dates[4]].reset_index(drop=True),
    )


def test_strict_quality_rejects_quarantined_source_row() -> None:
    bars = _bars([100.0, 101.0, 102.0])
    bars["audit_grade"] = "A"
    bars["quarantined"] = False
    bars.iloc[1, bars.columns.get_loc("audit_grade")] = "Q"
    bars.iloc[1, bars.columns.get_loc("quarantined")] = True

    report = validate_bars(bars, ["005930"], min_rows_per_ticker=1)

    assert report.blocking
    assert any(
        issue.check == "strict_source_quarantine" and issue.severity == "critical"
        for issue in report.issues
    )


def test_forward_label_is_next_open_to_future_open() -> None:
    trading = _bars([100, 100, 110, 121, 133.1], "005930").reset_index()
    benchmark = _bars([100, 100, 100, 100, 100], "069500").reset_index()
    bars = pd.concat([trading, benchmark]).set_index(["date", "ticker"]).sort_index()
    features = build_feature_panel(bars, ["005930"], "069500")

    labeled = add_forward_labels(
        features,
        bars,
        ["005930"],
        "069500",
        horizon_days=1,
        cost_buffer=0.05,
    )
    first_date = bars.index.get_level_values("date").unique()[0]

    assert labeled.loc[(first_date, "005930"), "forward_return"] == pytest.approx(0.10)
    assert labeled.loc[(first_date, "005930"), "forward_excess_return"] == pytest.approx(0.10)
    assert labeled.loc[(first_date, "005930"), "label"] == 1


def test_weekly_label_matches_next_rebalance_execution_open() -> None:
    trading = _bars(
        [100, 101, 102, 103, 104, 105, 110, 111, 112, 113, 114, 115],
        "005930",
    ).reset_index()
    benchmark = _bars([100] * 12, "069500").reset_index()
    bars = pd.concat([trading, benchmark]).set_index(["date", "ticker"]).sort_index()
    features = build_feature_panel(bars, ["005930"], "069500")

    labeled = add_weekly_rebalance_labels(
        features,
        bars,
        ["005930"],
        "069500",
        cost_buffer=0.0,
    )
    decisions = weekly_decision_dates(bars.index.get_level_values("date").unique())
    first = decisions[0]
    next_decision = decisions[1]
    opens = bars["open"].unstack("ticker")
    expected = (
        opens["005930"].shift(-1).loc[next_decision] / opens["005930"].shift(-1).loc[first] - 1
    )

    assert labeled.loc[(first, "005930"), "forward_return"] == pytest.approx(expected)
    non_decision = opens.index.difference(decisions)[0]
    assert pd.isna(labeled.loc[(non_decision, "005930"), "label"])


def test_ml_meta_filter_cannot_originate_a_position() -> None:
    dates = pd.bdate_range("2026-01-05", periods=5, name="date")
    base = pd.DataFrame({"A": 0.5, "B": 0.0}, index=dates)
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "ticker"])
    predictions = pd.DataFrame(
        {"probability": [0.9, 0.99] * len(dates)},
        index=index,
    )

    weights = ml_meta_weights(
        base,
        predictions,
        probability_threshold=0.52,
        max_gross=0.9,
        max_position=0.9,
        max_positions=2,
    )

    assert (weights["B"] == 0).all()
    assert (weights["A"] > 0).all()


def test_paper_ledger_acceptance_is_not_a_fill_and_is_idempotent(tmp_path: object) -> None:
    ledger = PaperLedger(tmp_path / "paper.sqlite3")
    intent = OrderIntent(
        idempotency_key="decision-1:005930:buy",
        ticker="005930",
        side=OrderSide.BUY,
        quantity=10,
        limit_price=80_000,
        strategy="turtle_s2",
    )

    accepted = ledger.accept(intent)
    retried = ledger.accept(intent)

    assert accepted.order_id == retried.order_id
    assert accepted.status is OrderStatus.ACCEPTED
    assert ledger.positions() == {}

    partial = ledger.record_fill(
        Fill("fill-1", accepted.order_id, 4, 79_900, "2026-01-05T00:01:00+00:00")
    )
    completed = ledger.record_fill(
        Fill("fill-2", accepted.order_id, 6, 80_000, "2026-01-05T00:02:00+00:00")
    )

    assert partial.status is OrderStatus.PARTIALLY_FILLED
    assert completed.status is OrderStatus.FILLED
    assert ledger.positions() == {"005930": 10}


def test_paper_ledger_rejects_idempotency_key_payload_drift(tmp_path: object) -> None:
    ledger = PaperLedger(tmp_path / "paper.sqlite3")
    original = OrderIntent(
        idempotency_key="decision-1",
        ticker="005930",
        side=OrderSide.BUY,
        quantity=10,
        limit_price=80_000,
        strategy="turtle_s2",
    )
    changed = OrderIntent(
        idempotency_key="decision-1",
        ticker="005930",
        side=OrderSide.BUY,
        quantity=11,
        limit_price=80_000,
        strategy="turtle_s2",
    )

    ledger.accept(original)

    with pytest.raises(ValueError, match="different order intent"):
        ledger.accept(changed)


def test_paper_ledger_rejects_duplicate_fill_id_payload_drift(tmp_path: object) -> None:
    ledger = PaperLedger(tmp_path / "paper.sqlite3")
    order = ledger.accept(
        OrderIntent(
            idempotency_key="decision-1",
            ticker="005930",
            side=OrderSide.BUY,
            quantity=10,
            limit_price=80_000,
            strategy="turtle_s2",
        )
    )
    original = Fill("fill-1", order.order_id, 4, 79_900, "2026-01-05T00:01:00+00:00")
    conflicting = Fill(
        "fill-1",
        order.order_id,
        5,
        79_900,
        "2026-01-05T00:01:00+00:00",
    )

    ledger.record_fill(original)

    with pytest.raises(ValueError, match="different fill payload"):
        ledger.record_fill(conflicting)


def test_kis_paper_submission_is_replayed_from_ledger(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = PaperLedger(tmp_path / "paper.sqlite3")
    client = KISPaperClient("app-key", "app-secret", "12345678")
    client._access_token = "paper-token"
    intent = OrderIntent(
        idempotency_key="decision-1",
        ticker="005930",
        side=OrderSide.BUY,
        quantity=10,
        limit_price=80_000,
        strategy="turtle_s2",
    )
    calls: list[dict[str, object]] = []

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "rt_cd": "0",
                "output": {"ODNO": "000123", "ORD_TMD": "090001"},
            }

    def fake_post(*args: object, **kwargs: object) -> Response:
        calls.append({"args": args, "kwargs": kwargs})
        return Response()

    monkeypatch.setattr("krx_ai_trader.execution.kis_paper.requests.post", fake_post)

    first = client.submit_cash_order(intent=intent, ledger=ledger)
    replay = client.submit_cash_order(intent=intent, ledger=ledger)
    persisted = ledger.accept(intent)

    assert first.broker_order_number == "000123"
    assert replay.broker_order_number == "000123"
    assert replay.raw == {"replayed_from_ledger": True}
    assert len(calls) == 1
    assert persisted.submission_state is SubmissionState.ACKNOWLEDGED


def test_kis_paper_rejects_string_side_before_http(tmp_path: object) -> None:
    ledger = PaperLedger(tmp_path / "paper.sqlite3")
    client = KISPaperClient("app-key", "app-secret", "12345678")
    invalid = OrderIntent(
        idempotency_key="decision-1",
        ticker="005930",
        side="buy",  # type: ignore[arg-type]
        quantity=10,
        limit_price=80_000,
        strategy="turtle_s2",
    )

    with pytest.raises(TypeError, match="OrderSide"):
        client.submit_cash_order(intent=invalid, ledger=ledger)


def test_kis_success_without_order_number_blocks_retry(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = PaperLedger(tmp_path / "paper.sqlite3")
    client = KISPaperClient("app-key", "app-secret", "12345678")
    client._access_token = "paper-token"
    intent = OrderIntent(
        idempotency_key="decision-1",
        ticker="005930",
        side=OrderSide.SELL,
        quantity=10,
        limit_price=None,
        strategy="turtle_s2",
    )
    calls = 0

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"rt_cd": "0", "output": {"ODNO": "", "ORD_TMD": "090001"}}

    def fake_post(*args: object, **kwargs: object) -> Response:
        nonlocal calls
        calls += 1
        return Response()

    monkeypatch.setattr("krx_ai_trader.execution.kis_paper.requests.post", fake_post)

    with pytest.raises(AmbiguousSubmissionError, match="reconciliation"):
        client.submit_cash_order(intent=intent, ledger=ledger)
    with pytest.raises(AmbiguousSubmissionError, match="reconcile"):
        client.submit_cash_order(intent=intent, ledger=ledger)

    assert calls == 1


def test_pretrade_gate_blocks_stale_or_unreconciled_state() -> None:
    gate = PreTradeRiskGate()
    state = RiskState(
        equity_krw=100_000_000,
        peak_equity_krw=100_000_000,
        daily_pnl_krw=0,
        quote_age_seconds=10,
        broker_reconciled=False,
        unknown_open_orders=1,
    )

    decision = gate.evaluate(pd.Series({"005930": 0.20}), state)

    assert not decision.approved
    assert set(decision.reasons) == {
        "stale_quote",
        "broker_not_reconciled",
        "unknown_open_orders",
    }
    assert decision.target_weights.sum() == 0


def test_walk_forward_train_window_is_purged_before_test(tmp_path: object) -> None:
    dates = pd.bdate_range("2022-01-03", periods=620, name="date")
    tickers = ["A", "B", "C"]
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    row_number = np.arange(len(index))
    signal = np.sin(row_number / 7)
    panel = pd.DataFrame(
        {
            "feature": signal,
            "candidate_score": 1.0,
            "rule_vote_count": 1.0,
            "base_rule_weight": 0.2,
            "forward_return": signal * 0.01,
            "forward_excess_return": signal * 0.01,
            "label": (signal > 0).astype(int),
        },
        index=index,
    )
    config = MLConfig(
        label_horizon_days=5,
        label_cost_buffer=0.003,
        min_train_days=504,
        rolling_train_days=504,
        refit_every_days=21,
        embargo_days=5,
        holdout_days=50,
        probability_threshold=0.52,
        max_iter=10,
        learning_rate=0.1,
        max_leaf_nodes=7,
        l2_regularization=1.0,
    )

    result = WalkForwardTrainer(config, random_seed=7).run(panel, model_dir=tmp_path)

    positions = {date_value: index for index, date_value in enumerate(dates)}
    for fold in result.folds:
        gap = positions[pd.Timestamp(fold.test_start)] - positions[pd.Timestamp(fold.train_end)]
        assert gap >= config.label_horizon_days + config.embargo_days + 1
    locked_folds = [fold for fold in result.folds if fold.evaluation_window == "frozen_test"]
    assert len(locked_folds) == 1
    assert locked_folds[0].test_start == result.frozen_test_start
    holdout_predictions = result.predictions.loc[
        result.predictions.index.get_level_values("date") >= pd.Timestamp(result.frozen_test_start)
    ]
    assert holdout_predictions["fold_id"].nunique() == 1
    assert holdout_predictions["train_end"].nunique() == 1
    assert not result.predictions.empty
    assert result.model_path.exists()
