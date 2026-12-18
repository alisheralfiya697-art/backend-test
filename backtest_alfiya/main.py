"""
main.py
-------
Command-line entry point that runs the complete stock backtesting pipeline:
1. Load & clean raw price data (data_loader.py)
2. Execute independent SMA crossover backtests (strategy.py)
3. Compute performance metrics & generate charts (metrics.py)
4. Save output/trades.csv, output/equity_curve.csv, output/equity_curve.png, and output/report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from data_loader import load_and_clean_data
from metrics import compute_all_metrics, plot_equity_curves
from strategy import run_backtest


def parse_args() -> argparse.Namespace:
    """Parse and validate CLI arguments for the backtesting pipeline."""
    parser = argparse.ArgumentParser(
        description="SMA Crossover Stock Market Backtesting Tool"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="prices.csv",
        help="Path to input price dataset CSV/Excel (default: prices.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Directory to write output files (default: output)",
    )
    parser.add_argument(
        "--fast",
        type=int,
        default=20,
        help="Fast SMA window in trading days (default: 20)",
    )
    parser.add_argument(
        "--slow",
        type=int,
        default=50,
        help="Slow SMA window in trading days (default: 50)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100000.0,
        help="Starting capital per stock in USD (default: 100000)",
    )
    parser.add_argument(
        "--cost",
        type=float,
        default=0.001,
        help="Transaction cost fraction per buy/sell (default: 0.001 = 0.1%%)",
    )
    args = parser.parse_args()

    if args.fast <= 0 or args.slow <= 0:
        parser.error("--fast and --slow must be positive integers.")
    if args.fast >= args.slow:
        parser.error("--fast must be strictly smaller than --slow.")
    if args.capital <= 0:
        parser.error("--capital must be a positive number.")
    if args.cost < 0 or args.cost >= 1:
        parser.error("--cost must be between 0 (inclusive) and 1 (exclusive).")

    return args


def print_summary(
    cleaning_summary: Dict[str, Any],
    metrics_by_symbol: Dict[str, Dict[str, Any]],
) -> None:
    """Print a clean, readable summary to the terminal."""
    print("=" * 68)
    print("DATA CLEANING SUMMARY")
    print("=" * 68)
    print(f"Raw rows loaded                 : {cleaning_summary['raw_rows']}")
    print(f"Cleaned rows retained           : {cleaning_summary['cleaned_rows']}")
    print(f"Excel-swapped dates repaired    : {cleaning_summary['excel_swapped_dates_repaired']}")
    print(f"Exact duplicates removed        : {cleaning_summary['exact_duplicates_removed']}")
    print(
        f"Remaining (symbol,date) dups    : {cleaning_summary['remaining_symbol_date_duplicates_removed']}"
    )
    print(f"Dropped missing OHLC rows       : {cleaning_summary['dropped_missing_ohlc']}")
    print(f"Dropped non-positive close rows : {cleaning_summary['dropped_non_positive_prices']}")
    print(
        f"Dropped OHLC rule violations    : {cleaning_summary['dropped_ohlc_relationship_violations']}"
    )
    print(
        f"Missing volume filled with 0    : {cleaning_summary['missing_or_negative_volume_filled_zero']}"
    )

    print("\n" + "=" * 68)
    print("BACKTEST PERFORMANCE SUMMARY (INDEPENDENT PER SYMBOL)")
    print("=" * 68)
    for symbol, m in metrics_by_symbol.items():
        pf_display = "N/A" if m["profit_factor"] is None else f"{m['profit_factor']:.2f}"
        print(f"\n[{symbol}] ({m['start_date']} to {m['end_date']}, {m['trading_days']} days)")
        print(f"  Final Equity      : ${m['final_equity']:,.2f}")
        print(f"  Total Return      : {m['total_return_pct']:.2f}%")
        print(f"  CAGR              : {m['cagr_pct']:.2f}%")
        print(f"  Sharpe Ratio      : {m['sharpe_ratio']:.4f}")
        print(
            f"  Max Drawdown      : {m['max_drawdown_pct']:.2f}% "
            f"(Peak: {m['drawdown_peak_date']}, Trough: {m['drawdown_trough_date']})"
        )
        print(f"  Trades            : {m['num_trades']} (Win Rate: {m['win_rate_pct']:.2f}%)")
        print(f"  Avg Win / Loss    : {m['avg_win_pct']:.2f}% / {m['avg_loss_pct']:.2f}%")
        print(f"  Profit Factor     : {pf_display}")
        print(f"  Transaction Costs : ${m['total_transaction_costs']:,.2f}")
        print(f"  Buy & Hold Return : {m['buy_and_hold_return_pct']:.2f}%")


def run_pipeline(args: argparse.Namespace) -> None:
    """Execute the full data cleaning, backtesting, metrics, and reporting pipeline."""
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & Clean Data
    cleaned_df, cleaning_summary = load_and_clean_data(args.input)

    # 2. Run Independent Backtests
    equity_df, trades_df = run_backtest(
        cleaned_df,
        fast_window=args.fast,
        slow_window=args.slow,
        initial_capital=args.capital,
        transaction_cost=args.cost,
    )

    # 3. Compute Performance Metrics
    metrics_by_symbol = compute_all_metrics(
        equity_df,
        trades_df,
        initial_capital=args.capital,
        transaction_cost=args.cost,
    )

    # 4. Write Expected Output Files
    trades_path = output_dir / "trades.csv"
    equity_csv_path = output_dir / "equity_curve.csv"
    equity_png_path = output_dir / "equity_curve.png"
    report_json_path = output_dir / "report.json"

    trades_df.to_csv(trades_path, index=False)

    equity_export = equity_df.copy()
    equity_export["date"] = equity_export["date"].dt.strftime("%Y-%m-%d")
    equity_export["fast_sma"] = equity_export["fast_sma"].round(4)
    equity_export["slow_sma"] = equity_export["slow_sma"].round(4)
    equity_export.to_csv(equity_csv_path, index=False)

    plot_equity_curves(
        equity_df,
        equity_png_path,
        initial_capital=args.capital,
        fast_window=args.fast,
        slow_window=args.slow,
    )

    report_payload = {
        "parameters": {
            "input": str(args.input),
            "output": str(args.output),
            "fast_sma": args.fast,
            "slow_sma": args.slow,
            "initial_capital_per_symbol": args.capital,
            "transaction_cost_rate": args.cost,
            "risk_free_rate": 0.04,
            "trading_days_per_year": 252,
        },
        "data_cleaning": cleaning_summary,
        "results": metrics_by_symbol,
    }
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print_summary(cleaning_summary, metrics_by_symbol)
    print(f"\nOutputs saved to: {output_dir.resolve()}")


def main() -> None:
    args = parse_args()
    try:
        run_pipeline(args)
    except (FileNotFoundError, ValueError, ImportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
