"""
metrics.py
----------
Calculates independent per-symbol performance metrics and generates the
equity curve & drawdown visualization chart.

Metrics computed per symbol:
- Total Return (%)
- CAGR (%)
- Annualized Sharpe Ratio (4% risk-free rate, 252 trading days)
- Maximum Drawdown (%) with Peak and Trough dates
- Number of Trades, Win Rate (%), Average Win (%), Average Loss (%)
- Profit Factor
- Total Transaction Costs ($)
- Buy-and-Hold Return (%)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for CLI execution
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd


RISK_FREE_RATE = 0.04
TRADING_DAYS_PER_YEAR = 252


def compute_symbol_metrics(
    symbol_equity: pd.DataFrame,
    symbol_trades: pd.DataFrame,
    initial_capital: float = 100000.0,
    transaction_cost: float = 0.001,
    risk_free_rate: float = RISK_FREE_RATE,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> Dict[str, Any]:
    """Compute all required performance metrics safely for a single stock symbol."""
    if symbol_equity.empty:
        raise ValueError("Cannot compute metrics on an empty equity DataFrame.")
    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    eq_df = symbol_equity.sort_values("date").reset_index(drop=True)
    equity = eq_df["equity"].astype(float).dropna()
    if equity.empty:
        raise ValueError("Equity series contains no valid numeric values.")

    dates = pd.to_datetime(eq_df["date"])
    start_date = dates.iloc[0]
    end_date = dates.iloc[-1]
    final_equity = float(equity.iloc[-1])

    # 1. Total Return (%)
    total_return_pct = ((final_equity - initial_capital) / initial_capital) * 100.0

    # 2. CAGR (%) using calendar years between first and last trading day
    years = (end_date - start_date).days / 365.25
    if years > 0 and final_equity > 0:
        cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    else:
        cagr_pct = 0.0

    # 3. Sharpe Ratio (annualized, 4% risk-free rate, 252 trading days)
    daily_returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    daily_rf = risk_free_rate / trading_days if trading_days > 0 else 0.0
    excess_returns = daily_returns - daily_rf
    std_dev = float(excess_returns.std(ddof=1)) if len(excess_returns) > 1 else 0.0
    if std_dev > 1e-12 and np.isfinite(std_dev):
        sharpe_ratio = float(np.sqrt(trading_days) * (excess_returns.mean() / std_dev))
    else:
        sharpe_ratio = 0.0

    # 4. Maximum Drawdown and Peak / Trough dates
    running_max = equity.cummax()
    safe_running_max = running_max.replace(0.0, np.nan)
    drawdown = ((equity - running_max) / safe_running_max).fillna(0.0)
    trough_pos = int(drawdown.idxmin())
    max_drawdown_pct = float(drawdown.iloc[trough_pos] * 100.0)
    trough_date = dates.iloc[trough_pos].strftime("%Y-%m-%d")

    if max_drawdown_pct < 0:
        peak_pos = int(equity.iloc[: trough_pos + 1].idxmax())
        peak_date = dates.iloc[peak_pos].strftime("%Y-%m-%d")
    else:
        peak_date = start_date.strftime("%Y-%m-%d")

    # 5-8. Trade statistics & transaction costs
    num_trades = int(len(symbol_trades))
    if num_trades > 0:
        valid_trades = symbol_trades.dropna(subset=["pnl", "return_pct"])
        winning = valid_trades[valid_trades["pnl"] > 0]
        losing = valid_trades[valid_trades["pnl"] <= 0]

        num_wins = int(len(winning))
        num_losses = int(len(losing))
        win_rate_pct = (num_wins / num_trades) * 100.0 if num_trades > 0 else 0.0
        avg_win_pct = float(winning["return_pct"].mean()) if num_wins > 0 else 0.0
        avg_loss_pct = float(losing["return_pct"].mean()) if num_losses > 0 else 0.0

        gross_profit = float(winning["pnl"].sum()) if num_wins > 0 else 0.0
        gross_loss = abs(float(losing["pnl"].sum())) if num_losses > 0 else 0.0
        if gross_loss > 0:
            profit_factor: float | None = round(gross_profit / gross_loss, 4)
        else:
            profit_factor = None if gross_profit > 0 else 0.0

        total_tx_costs = float(
            (
                valid_trades["entry_price"] * valid_trades["shares"]
                + valid_trades["exit_price"] * valid_trades["shares"]
            ).sum()
            * transaction_cost
        )
    else:
        num_wins = 0
        num_losses = 0
        win_rate_pct = 0.0
        avg_win_pct = 0.0
        avg_loss_pct = 0.0
        profit_factor = 0.0
        total_tx_costs = 0.0

    # 9. Buy-and-Hold Return (%) from first close to last close
    first_close = float(eq_df["close"].iloc[0])
    last_close = float(eq_df["close"].iloc[-1])
    if first_close > 0 and pd.notna(first_close) and pd.notna(last_close):
        buy_and_hold_return_pct = ((last_close - first_close) / first_close) * 100.0
    else:
        buy_and_hold_return_pct = 0.0

    return {
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "trading_days": int(len(eq_df)),
        "initial_capital": round(float(initial_capital), 2),
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "drawdown_peak_date": peak_date,
        "drawdown_trough_date": trough_date,
        "num_trades": num_trades,
        "winning_trades": num_wins,
        "losing_trades": num_losses,
        "win_rate_pct": round(win_rate_pct, 2),
        "avg_win_pct": round(avg_win_pct, 2),
        "avg_loss_pct": round(avg_loss_pct, 2),
        "profit_factor": profit_factor,
        "total_transaction_costs": round(total_tx_costs, 2),
        "buy_and_hold_return_pct": round(buy_and_hold_return_pct, 2),
    }


def compute_all_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_capital: float = 100000.0,
    transaction_cost: float = 0.001,
) -> Dict[str, Dict[str, Any]]:
    """Compute independent performance metrics for each symbol."""
    if equity_df.empty:
        raise ValueError("Cannot compute metrics because equity DataFrame is empty.")

    results: Dict[str, Dict[str, Any]] = {}
    for symbol, sym_eq in equity_df.groupby("symbol", sort=True):
        sym_tr = (
            trades_df[trades_df["symbol"] == symbol]
            if not trades_df.empty
            else pd.DataFrame()
        )
        results[str(symbol)] = compute_symbol_metrics(
            sym_eq,
            sym_tr,
            initial_capital=initial_capital,
            transaction_cost=transaction_cost,
        )
    return results


def plot_equity_curves(
    equity_df: pd.DataFrame,
    output_path: str | Path,
    initial_capital: float = 100000.0,
    fast_window: int = 20,
    slow_window: int = 50,
) -> None:
    """
    Plot daily equity curves and drawdown curves for each symbol on a clean
    two-panel figure and save to output_path.
    """
    if equity_df.empty:
        raise ValueError("Cannot plot equity curves from an empty DataFrame.")

    colors = {
        "AAPL": "#1f77b4",
        "GOOGL": "#2ca02c",
        "MSFT": "#d62728",
    }

    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    for symbol, sym_eq in equity_df.groupby("symbol", sort=True):
        sub = sym_eq.sort_values("date")
        dates = pd.to_datetime(sub["date"])
        equity = sub["equity"].astype(float)
        running_max = equity.cummax().replace(0.0, np.nan)
        drawdown_pct = (((equity - running_max) / running_max) * 100.0).fillna(0.0)

        color = colors.get(str(symbol), None)
        final_val = equity.iloc[-1]
        ax_eq.plot(
            dates,
            equity,
            label=f"{symbol} (Final: ${final_val:,.0f})",
            linewidth=2.0,
            color=color,
        )
        ax_dd.plot(
            dates,
            drawdown_pct,
            label=f"{symbol} Max DD: {drawdown_pct.min():.2f}%",
            linewidth=1.5,
            color=color,
        )

    ax_eq.axhline(
        y=initial_capital,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label=f"Starting Capital (${initial_capital:,.0f})",
    )
    ax_eq.set_title(
        f"SMA Crossover Backtest ({fast_window}/{slow_window} Days) — Independent Equity Curves",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax_eq.set_ylabel("Portfolio Equity ($)", fontsize=11)
    ax_eq.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax_eq.grid(True, linestyle=":", alpha=0.6)
    ax_eq.legend(loc="upper left", frameon=True)

    ax_dd.set_title("Portfolio Drawdown (%)", fontsize=11, fontweight="bold", pad=8)
    ax_dd.set_ylabel("Drawdown (%)", fontsize=11)
    ax_dd.set_xlabel("Date", fontsize=11)
    ax_dd.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax_dd.grid(True, linestyle=":", alpha=0.6)
    ax_dd.legend(loc="lower left", frameon=True, fontsize=9)

    ax_dd.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=30)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
