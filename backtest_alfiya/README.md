# Stock Market SMA Crossover Backtesting Tool

## 1. Setup, Python Version & Installation

- **Python Version:** Python 3.9+ (tested on `Python 3.11.2`)
- **Dependencies (`requirements.txt`):** `pandas`, `numpy`, `matplotlib`, `openpyxl`

```bash
cd backtest_alfiya
pip install -r requirements.txt
```

---

## 2. Execution Command & Project Structure

Run the full backtesting pipeline with one command from inside `backtest_alfiya/`:

```bash
python main.py --input prices.csv --output output --fast 20 --slow 50 --capital 100000 --cost 0.001
```

Or run with defaults (`prices.csv`, `output/`, `20/50` SMA, `$100,000` capital per stock, `0.1%` cost):

```bash
python main.py
```

### Project Structure

```text
backtest_alfiya/
├── README.md
├── requirements.txt
├── main.py              # CLI pipeline runner and output generator
├── data_loader.py       # CSV/Excel ingestion, cleaning, validation, and sorting
├── strategy.py          # Long-only 20/50 SMA crossover engine (next-day open execution)
├── metrics.py           # Per-stock performance metrics and chart plotting
├── prices.csv           # Original messy price dataset (unchanged)
└── output/
    ├── trades.csv           # Trade log: symbol, entry_date, entry_price, exit_date, exit_price, shares, pnl, return_pct
    ├── equity_curve.csv     # Daily equity, cash, shares, and SMA values per stock
    ├── equity_curve.png     # Two-panel equity curve and drawdown chart
    └── report.json          # JSON summary of parameters, cleaning stats, and performance metrics
```

---

## 3. Data Cleaning Decisions (`data_loader.py`)

Inspecting the raw `prices.csv` dataset (`2,271` rows across `AAPL`, `GOOGL`, and `MSFT`) revealed several real-world data issues handled deterministically:

1. **Mixed Delimiters & Date Formats:** Normalizes mixed delimiters (`,`, `;`, `\t`, `|`) before parsing with `pandas`, and parses mixed date formats (`YYYY-MM-DD`, `MM/DD/YYYY`, `YYYY/MM/DD`, `DD-MM-YYYY`, etc.) into standardized `pd.Timestamp` values.
2. **Excel Locale Date-Swap Repair (`37` rows):** `MM/DD/YYYY` strings with `day <= 12` opened under a `DD/MM/YYYY` Excel locale caused month/day swaps, resulting in weekend rows, post-window dates (`2025-12-02`/`03`), and `(symbol, date)` collisions. Using unambiguous dates (`day > 12`) to anchor the trading window (`2023-01-03` to `2025-11-17`) and checking adjacent 4-day neighbor prices during collisions, `37` swapped dates were restored to their true trading dates.
3. **Deduplication (`46` rows removed):** Removed `45` exact OHLC duplicates (preferring rows with non-missing volume) and `1` remaining `(symbol, date)` duplicate.
4. **Missing & Invalid Values (`54` rows dropped, `55` volumes filled):**
   - Dropped `28` rows with missing `close` values (`NaN`) rather than interpolating synthetic prices.
   - Dropped `11` rows with non-positive `close` prices (`0.0` and `-100.0`).
   - Dropped `15` rows violating OHLC bounds (`close > high` by ~5x).
   - Filled `55` missing `volume` entries with `0` because SMA signals depend solely on `open` and `close` prices.
5. **Sorting & Empty-Dataset Protection:** Retained `2,171` valid records (`AAPL`: 725, `GOOGL`: 727, `MSFT`: 719) sorted chronologically by `symbol` and `date`, and added explicit guards against empty files or empty post-cleaning datasets.

---

## 4. Strategy Rules & Actual Results Summary

### Strategy Rules (`strategy.py`)
- **Indicators:** 20-day Fast SMA and 50-day Slow SMA on daily closing prices.
- **Signals:** Buy when Fast SMA crosses above Slow SMA; Sell when Fast SMA crosses below Slow SMA.
- **Execution (No Look-Ahead Bias):** Signals detected at day `t` close execute at **day `t+1` opening price**.
- **Capital & Costs:** Independent `$100,000` starting capital per stock, 100% available cash deployed per entry, long-only (no leverage, no short selling), `0.1%` (`0.001`) transaction cost per buy and sell, and end-of-backtest liquidation at the final close.
- **Risk-Free Rate:** `4.0%` annualized across `252` trading days for Sharpe ratio.

### Actual Results (`20/50 SMA`, `$100,000` Capital, `0.1%` Cost)

| Stock | Days | Final Equity | Total Return | CAGR | Sharpe Ratio | Max Drawdown (Peak -> Trough) | Trades | Win Rate | Avg Win / Loss | Profit Factor | Tx Costs | Buy & Hold |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AAPL** | 725 | $76,329.49 | -23.67% | -8.98% | -0.7269 | -28.82% (`2024-06-19` -> `2025-07-28`) | 6 | 16.67% | +10.37% / -7.06% | 0.28 | $1,084.73 | -30.28% |
| **GOOGL** | 727 | $98,689.75 | -1.31% | -0.46% | -0.0810 | -31.83% (`2023-05-19` -> `2023-12-06`) | 8 | 62.50% | +4.74% / -7.41% | 0.94 | $1,547.68 | +14.14% |
| **MSFT** | 719 | $107,781.24 | +7.78% | +2.64% | 0.0060 | -23.10% (`2024-12-11` -> `2025-06-06`) | 6 | 33.33% | +10.47% / -3.00% | 1.56 | $1,296.76 | -26.31% |

---

## 5. Limitations

1. **Trend-Following Lag (Whipsaw Risk):** Moving average crossovers react after trends start and can incur repeated small losses in choppy, range-bound periods.
2. **Fractional Shares:** Allocates 100% of cash using fractional shares rather than rounding down to integer lots.
3. **Flat Fee Assumption:** Models a constant `0.1%` transaction cost per side without bid-ask spread or market impact slippage.
4. **Dropped Invalid Bars:** Dropping `54` rows with corrupted `close` prices avoids fabricating prices but leaves minor 1-day gaps in rolling SMA windows (~2.4% of rows).
5. **Untuned Parameters:** Uses fixed `20/50` SMA windows across all stocks without out-of-sample or walk-forward optimization.
