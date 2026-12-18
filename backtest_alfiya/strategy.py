"""
strategy.py
-----------
Implements a long-only Simple Moving Average (SMA) crossover backtesting engine.

Key trading rules:
- Fast SMA (default 20 days) and Slow SMA (default 50 days) on daily close prices.
- BUY signal: fast SMA crosses above slow SMA -> enter long on NEXT day's open.
- SELL signal: fast SMA crosses below slow SMA -> exit long on NEXT day's open.
- Uses 100% of available cash when buying (long-only, no leverage, no shorting).
- Applies transaction cost (default 0.1% = 0.001) on both buys and sells.
- Liquidates any open position at the final trading day's close price.
- Each stock symbol is backtested independently starting with full initial capital.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd


TRADE_COLUMNS = [
    "symbol",
    "entry_date",
    "entry_price",
    "exit_date",
    "exit_price",
    "shares",
    "pnl",
    "return_pct",
]


def backtest_symbol(
    symbol_df: pd.DataFrame,
    fast_window: int = 20,
    slow_window: int = 50,
    initial_capital: float = 100000.0,
    transaction_cost: float = 0.001,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the SMA crossover backtest independently for a single stock's sorted DataFrame.

    Returns:
        equity_df: Daily equity curve and indicators for this symbol.
        trades_df: Completed trades for this symbol matching TRADE_COLUMNS.
    """
    if symbol_df.empty:
        raise ValueError("Cannot run backtest on an empty symbol dataset.")
    if fast_window <= 0 or slow_window <= 0:
        raise ValueError("SMA windows must be positive integers.")
    if fast_window >= slow_window:
        raise ValueError("Fast SMA window must be strictly smaller than Slow SMA window.")
    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")
    if transaction_cost < 0 or transaction_cost >= 1:
        raise ValueError("Transaction cost must be in [0, 1).")

    df = symbol_df.sort_values("date").reset_index(drop=True).copy()
    symbol = str(df["symbol"].iloc[0])

    # Compute rolling SMAs strictly using past and current day's close (no future data)
    df["fast_sma"] = df["close"].rolling(window=fast_window, min_periods=fast_window).mean()
    df["slow_sma"] = df["close"].rolling(window=slow_window, min_periods=slow_window).mean()

    cash = float(initial_capital)
    shares = 0.0
    entry_date = None
    entry_price = 0.0
    entry_outlay = 0.0
    pending_action = None  # "BUY" or "SELL" scheduled for next trading day's open

    trades: List[Dict[str, object]] = []
    equity_records: List[Dict[str, object]] = []

    n = len(df)
    for i in range(n):
        row = df.iloc[i]
        curr_date = row["date"]
        open_price = float(row["open"])
        close_price = float(row["close"])

        if open_price <= 0 or close_price <= 0:
            raise ValueError(
                f"Invalid non-positive price encountered for {symbol} on {curr_date}."
            )

        # Step 1: Execute any signal generated at the previous trading day's close
        # using TODAY'S opening price (prevents look-ahead bias).
        if pending_action == "BUY" and shares == 0.0 and cash > 0.0:
            shares = cash / (open_price * (1.0 + transaction_cost))
            entry_outlay = cash
            entry_date = curr_date
            entry_price = open_price
            cash = 0.0
        elif pending_action == "SELL" and shares > 0.0:
            gross_proceeds = shares * open_price
            net_proceeds = gross_proceeds * (1.0 - transaction_cost)
            pnl = net_proceeds - entry_outlay
            return_pct = (pnl / entry_outlay) * 100.0 if entry_outlay > 0 else 0.0

            trades.append(
                {
                    "symbol": symbol,
                    "entry_date": entry_date.strftime("%Y-%m-%d"),
                    "entry_price": round(entry_price, 4),
                    "exit_date": curr_date.strftime("%Y-%m-%d"),
                    "exit_price": round(open_price, 4),
                    "shares": round(shares, 6),
                    "pnl": round(pnl, 2),
                    "return_pct": round(return_pct, 4),
                }
            )
            cash = net_proceeds
            shares = 0.0
            entry_date = None
            entry_price = 0.0
            entry_outlay = 0.0

        pending_action = None

        # Step 2: Liquidate any open position at the final trading day's close price
        is_last_day = i == (n - 1)
        if is_last_day and shares > 0.0:
            gross_proceeds = shares * close_price
            net_proceeds = gross_proceeds * (1.0 - transaction_cost)
            pnl = net_proceeds - entry_outlay
            return_pct = (pnl / entry_outlay) * 100.0 if entry_outlay > 0 else 0.0

            trades.append(
                {
                    "symbol": symbol,
                    "entry_date": entry_date.strftime("%Y-%m-%d"),
                    "entry_price": round(entry_price, 4),
                    "exit_date": curr_date.strftime("%Y-%m-%d"),
                    "exit_price": round(close_price, 4),
                    "shares": round(shares, 6),
                    "pnl": round(pnl, 2),
                    "return_pct": round(return_pct, 4),
                }
            )
            cash = net_proceeds
            shares = 0.0
            entry_date = None
            entry_price = 0.0
            entry_outlay = 0.0

        # Step 3: Record end-of-day mark-to-market portfolio equity
        equity = cash + shares * close_price
        equity_records.append(
            {
                "date": curr_date,
                "symbol": symbol,
                "open": open_price,
                "close": close_price,
                "fast_sma": row["fast_sma"],
                "slow_sma": row["slow_sma"],
                "cash": round(cash, 2),
                "shares": round(shares, 6),
                "equity": round(equity, 2),
            }
        )

        # Step 4: Evaluate SMA crossover at today's close for NEXT day's open
        if not is_last_day and i > 0:
            prev_fast = df.at[i - 1, "fast_sma"]
            prev_slow = df.at[i - 1, "slow_sma"]
            curr_fast = row["fast_sma"]
            curr_slow = row["slow_sma"]

            if (
                pd.notna(prev_fast)
                and pd.notna(prev_slow)
                and pd.notna(curr_fast)
                and pd.notna(curr_slow)
            ):
                if shares == 0.0 and prev_fast <= prev_slow and curr_fast > curr_slow:
                    pending_action = "BUY"
                elif shares > 0.0 and prev_fast >= prev_slow and curr_fast < curr_slow:
                    pending_action = "SELL"

    equity_df = pd.DataFrame(equity_records)
    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    return equity_df, trades_df


def run_backtest(
    cleaned_df: pd.DataFrame,
    fast_window: int = 20,
    slow_window: int = 50,
    initial_capital: float = 100000.0,
    transaction_cost: float = 0.001,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run independent backtests for every stock symbol in cleaned_df."""
    if cleaned_df.empty:
        raise ValueError("Cannot run backtest on an empty dataset.")

    all_equities: List[pd.DataFrame] = []
    all_trades: List[pd.DataFrame] = []

    for _, sym_df in cleaned_df.groupby("symbol", sort=True):
        eq_df, tr_df = backtest_symbol(
            sym_df,
            fast_window=fast_window,
            slow_window=slow_window,
            initial_capital=initial_capital,
            transaction_cost=transaction_cost,
        )
        all_equities.append(eq_df)
        if not tr_df.empty:
            all_trades.append(tr_df)

    combined_equity = (
        pd.concat(all_equities, ignore_index=True)
        if all_equities
        else pd.DataFrame()
    )
    combined_trades = (
        pd.concat(all_trades, ignore_index=True)
        if all_trades
        else pd.DataFrame(columns=TRADE_COLUMNS)
    )
    return combined_equity, combined_trades
