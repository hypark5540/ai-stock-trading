from __future__ import annotations

import math

import numpy as np

from krx_ai_trader.backtest.engine import BacktestResult


def performance_metrics(result: BacktestResult) -> dict[str, float | int | str]:
    daily = result.daily
    if daily.empty:
        raise ValueError(f"Backtest {result.strategy_name!r} produced no daily rows")
    returns = daily["net_return"].astype(float)
    final_equity = float(daily["equity"].iloc[-1])
    total_return = final_equity / result.initial_capital_krw - 1
    elapsed_days = max(1, int((daily.index[-1] - daily.index[0]).days))
    years = elapsed_days / 365.25
    cagr = (final_equity / result.initial_capital_krw) ** (1 / years) - 1
    annual_volatility = float(returns.std(ddof=1) * math.sqrt(252))
    annual_return_arithmetic = float(returns.mean() * 252)
    sharpe = (
        annual_return_arithmetic / annual_volatility
        if annual_volatility > 1e-12
        else float("nan")
    )
    downside_deviation = float(
        np.sqrt(np.mean(np.minimum(returns.to_numpy(), 0.0) ** 2))
        * math.sqrt(252)
    )
    sortino = (
        annual_return_arithmetic / downside_deviation
        if downside_deviation > 1e-12
        else float("nan")
    )
    equity_with_start = np.r_[result.initial_capital_krw, daily["equity"].to_numpy()]
    running_peak = np.maximum.accumulate(equity_with_start)
    drawdown = equity_with_start / running_peak - 1
    max_drawdown = float(drawdown.min())
    calmar = cagr / abs(max_drawdown) if max_drawdown < -1e-12 else float("nan")
    return {
        "strategy": result.strategy_name,
        "start": daily.index[0].date().isoformat(),
        "end": daily.index[-1].date().isoformat(),
        "trading_days": int(len(daily)),
        "total_return": total_return,
        "cagr": cagr,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "hit_rate": float((returns > 0).mean()),
        "annual_turnover": float(daily["turnover"].mean() * 252),
        "average_gross_exposure": float(daily["gross_exposure"].mean()),
        "risk_limit_breach_days": int(daily["risk_limit_breach"].sum()),
        "total_cost_fraction": float(daily["cost_fraction"].sum()),
        "trade_count": int(len(result.trades)),
        "final_equity_krw": final_equity,
    }
