"""
data_loader.py
--------------
Loads and cleans messy stock price datasets (CSV or Excel) for backtesting.

Responsibilities:
1. Validate input file existence, format, and non-empty contents.
2. Handle mixed delimiters (comma, semicolon, tab, pipe) and load via pandas.
3. Parse mixed and ambiguous date formats safely into standardized Timestamps.
4. Convert OHLC and volume columns to numeric values.
5. Repair Excel-locale-swapped dates (MM/DD vs DD/MM) when objective evidence exists.
6. Handle missing/invalid values and validate OHLC price relationships.
7. Remove duplicate (symbol, date) records and sort by symbol and date.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd


REQUIRED_COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume"]
NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume"]
SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}

# Deterministic date formats tried in order before flexible fallback parsing
DATE_FORMATS = [
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y",
    "%m/%d/%y",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d/%m/%y",
    "%m-%d-%Y",
    "%Y.%m.%d",
    "%d.%m.%Y",
    "%b %d, %Y",
    "%d %b %Y",
]


def _normalize_mixed_delimiters(raw_text: str) -> str:
    """
    Convert CSV text that may contain mixed delimiters (';', '\\t', '|', ',')
    into a clean comma-separated text buffer so pandas can parse every row.
    """
    lines = raw_text.splitlines()
    if not lines:
        return raw_text

    normalized_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        parsed_comma = next(csv.reader([stripped], delimiter=","))
        if len(parsed_comma) == len(REQUIRED_COLUMNS):
            normalized_lines.append(stripped)
            continue

        replaced = False
        for candidate_sep in [";", "\t", "|"]:
            parsed_alt = next(csv.reader([stripped], delimiter=candidate_sep))
            if len(parsed_alt) == len(REQUIRED_COLUMNS):
                buf = io.StringIO()
                writer = csv.writer(buf)
                writer.writerow(parsed_alt)
                normalized_lines.append(buf.getvalue().rstrip("\r\n"))
                replaced = True
                break

        if not replaced:
            normalized_lines.append(stripped)

    return "\n".join(normalized_lines)


def _read_raw_file(filepath: Path) -> pd.DataFrame:
    """Load raw data from a CSV (handling mixed delimiters) or Excel file."""
    suffix = filepath.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Supported formats: .csv, .xlsx"
        )

    if suffix == ".xlsx":
        try:
            df = pd.read_excel(filepath, dtype=object)
        except ImportError as exc:
            raise ImportError(
                "Reading Excel files requires 'openpyxl'. Install it with: pip install openpyxl"
            ) from exc
        if df.empty:
            raise ValueError(f"Input Excel file '{filepath}' contains no data rows.")
        return df

    try:
        raw_text = filepath.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw_text = filepath.read_text(encoding="latin-1")

    if not raw_text.strip():
        raise ValueError(f"Input CSV file '{filepath}' is empty.")

    cleaned_csv_text = _normalize_mixed_delimiters(raw_text)
    if not cleaned_csv_text.strip():
        raise ValueError(f"Input CSV file '{filepath}' contains no readable rows.")

    try:
        df = pd.read_csv(io.StringIO(cleaned_csv_text), dtype=object)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Input CSV file '{filepath}' contains no columns or rows.") from exc

    if df.empty:
        raise ValueError(f"Input CSV file '{filepath}' contains a header but no data rows.")
    return df


def _parse_mixed_date(value: Any) -> pd.Timestamp:
    """
    Parse a single date value (datetime object or string in mixed formats)
    into a normalized pd.Timestamp. Returns pd.NaT if unparseable or invalid.
    """
    if pd.isna(value):
        return pd.NaT

    if isinstance(value, pd.Timestamp):
        return value.normalize()

    text = str(value).strip()
    if not text or text.upper() in {"NAN", "NAT", "NONE", "NULL", "N/A"}:
        return pd.NaT

    for fmt in DATE_FORMATS:
        try:
            return pd.Timestamp(pd.to_datetime(text, format=fmt)).normalize()
        except (ValueError, TypeError):
            continue

    parsed = pd.to_datetime(text, errors="coerce", dayfirst=False)
    if pd.isna(parsed):
        return pd.NaT
    return pd.Timestamp(parsed).normalize()


def _repair_excel_swapped_dates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Repair dates where Excel (under a DD/MM/YYYY locale) swapped month and day
    on MM/DD/YYYY entries (where day <= 12).

    Only repairs dates with objective evidence:
    1. Date falls on a weekend (Sat/Sun) or outside the unambiguous trading window,
       while swapping month & day produces a valid in-range weekday.
    2. Two rows share the same (symbol, date) with different prices (collision),
       and swapping one row's month & day places it on an unoccupied weekday whose
       neighboring prices match closely.
    """
    if df.empty:
        return df, 0

    repaired_groups = []
    repaired_count = 0

    for _, group in df.groupby("symbol", sort=False):
        sub = group.copy().reset_index(drop=True)
        unambiguous = sub[sub["date"].dt.day > 12]
        if unambiguous.empty:
            repaired_groups.append(sub)
            continue

        min_valid_date = unambiguous["date"].min()
        max_valid_date = unambiguous["date"].max()

        # Pass 1: Repair weekend dates and post-window dates
        for idx, row in sub.iterrows():
            d = row["date"]
            if d.month <= 12 and d.day <= 12 and d.month != d.day:
                swapped = pd.Timestamp(year=d.year, month=d.day, day=d.month)
                is_invalid_trading_day = (d.dayofweek >= 5) or (d > max_valid_date)
                swapped_is_valid = (
                    swapped.dayofweek < 5
                    and min_valid_date <= swapped <= max_valid_date
                )
                if is_invalid_trading_day and swapped_is_valid:
                    sub.at[idx, "date"] = swapped
                    repaired_count += 1

        # Pass 2: Resolve conflicting (symbol, date) collisions caused by swapped dates
        date_counts = sub["date"].value_counts()
        colliding_dates = date_counts[date_counts > 1].index.tolist()

        for col_date in colliding_dates:
            if not (
                col_date.month <= 12
                and col_date.day <= 12
                and col_date.month != col_date.day
            ):
                continue

            swapped = pd.Timestamp(
                year=col_date.year, month=col_date.day, day=col_date.month
            )
            if swapped.dayofweek >= 5 or not (
                min_valid_date <= swapped <= max_valid_date
            ):
                continue
            if (sub["date"] == swapped).any():
                continue

            candidates = sub[sub["date"] == col_date]
            nbr_orig = sub[
                (sub["date"] >= col_date - pd.Timedelta(days=4))
                & (sub["date"] <= col_date + pd.Timedelta(days=4))
                & (sub["date"] != col_date)
            ]["open"].median()
            nbr_swap = sub[
                (sub["date"] >= swapped - pd.Timedelta(days=4))
                & (sub["date"] <= swapped + pd.Timedelta(days=4))
                & (sub["date"] != swapped)
            ]["open"].median()

            if pd.isna(nbr_orig) or pd.isna(nbr_swap):
                continue

            best_idx = None
            best_score = float("inf")
            for c_idx, c_row in candidates.iterrows():
                if pd.isna(c_row["open"]):
                    continue
                err_orig = abs(c_row["open"] - nbr_orig) / max(nbr_orig, 1e-9)
                err_swap = abs(c_row["open"] - nbr_swap) / max(nbr_swap, 1e-9)
                score = err_swap - err_orig
                if score < best_score:
                    best_score = score
                    best_idx = c_idx

            if best_idx is not None and best_score < 0:
                sub.at[best_idx, "date"] = swapped
                repaired_count += 1

        repaired_groups.append(sub)

    return pd.concat(repaired_groups, ignore_index=True), repaired_count


def load_and_clean_data(filepath: str | Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load raw stock price data from CSV/Excel, clean and validate all records,
    and return (cleaned_dataframe, cleaning_summary_dict).
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Input path is not a file: {path}")

    df = _read_raw_file(path)
    raw_row_count = len(df)

    # Standardize and verify required columns
    df.columns = [str(col).strip().lower() for col in df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. Expected: {REQUIRED_COLUMNS}"
        )
    df = df[REQUIRED_COLUMNS].copy()

    # Clean symbol names safely (avoid converting genuine NaNs into literal "NAN")
    raw_sym = df["symbol"].where(df["symbol"].notna(), pd.NA)
    df["symbol"] = raw_sym.astype("string").str.strip().str.upper()
    df.loc[
        df["symbol"].isin(["", "NAN", "NONE", "NULL", "N/A"]), "symbol"
    ] = pd.NA

    # Parse mixed date formats safely
    df["date"] = df["date"].apply(_parse_mixed_date)
    invalid_date_rows = int(df["date"].isna().sum())

    # Drop rows missing symbol or valid date
    before_sym_dt = len(df)
    df = df.dropna(subset=["symbol", "date"]).copy()
    df["symbol"] = df["symbol"].astype(str)
    dropped_symbol_or_date = before_sym_dt - len(df)

    if df.empty:
        raise ValueError(
            "No rows with valid symbol and date remain after parsing input data."
        )

    # Convert OHLC and volume columns to numeric values
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill missing or negative volume with 0 so valid OHLC bars are retained
    missing_volume_mask = df["volume"].isna() | (df["volume"] < 0)
    volume_filled_count = int(missing_volume_mask.sum())
    df.loc[missing_volume_mask, "volume"] = 0.0

    # Remove exact OHLC duplicates first (preferring rows with higher/non-zero volume)
    before_exact_dedup = len(df)
    df = df.sort_values(
        by=["symbol", "date", "open", "high", "low", "close", "volume"],
        ascending=[True, True, True, True, True, True, False],
    )
    df = df.drop_duplicates(
        subset=["symbol", "date", "open", "high", "low", "close"], keep="first"
    ).copy()
    exact_duplicates_removed = before_exact_dedup - len(df)

    # Repair Excel-swapped MM/DD vs DD/MM dates before final deduplication
    df, repaired_dates_count = _repair_excel_swapped_dates(df)

    # Validate OHLC presence, positivity, and high/low price relationships
    missing_ohlc_mask = df[["open", "high", "low", "close"]].isna().any(axis=1)
    missing_ohlc_count = int(missing_ohlc_mask.sum())

    non_positive_mask = (
        ~missing_ohlc_mask
        & (
            (df["open"] <= 0)
            | (df["high"] <= 0)
            | (df["low"] <= 0)
            | (df["close"] <= 0)
        )
    )
    non_positive_count = int(non_positive_mask.sum())

    ohlc_violation_mask = (
        ~missing_ohlc_mask
        & ~non_positive_mask
        & (
            (df["high"] < df["low"])
            | (df["open"] < df["low"])
            | (df["open"] > df["high"])
            | (df["close"] < df["low"])
            | (df["close"] > df["high"])
        )
    )
    ohlc_violation_count = int(ohlc_violation_mask.sum())

    invalid_price_mask = missing_ohlc_mask | non_positive_mask | ohlc_violation_mask
    df = df[~invalid_price_mask].copy()

    if df.empty:
        raise ValueError(
            "No valid rows remain after price validation. Check input OHLC values."
        )

    # Remove any remaining duplicate (symbol, date) records
    before_sym_date_dedup = len(df)
    df = df.drop_duplicates(subset=["symbol", "date"], keep="first").copy()
    remaining_symbol_date_dups = before_sym_date_dedup - len(df)

    # Sort cleanly by symbol and date
    df = df.sort_values(by=["symbol", "date"], ascending=[True, True]).reset_index(
        drop=True
    )
    df["volume"] = df["volume"].round().astype(int)

    summary: Dict[str, Any] = {
        "raw_rows": raw_row_count,
        "cleaned_rows": len(df),
        "dropped_invalid_symbol_or_date": dropped_symbol_or_date,
        "unparseable_dates": invalid_date_rows,
        "excel_swapped_dates_repaired": repaired_dates_count,
        "exact_duplicates_removed": exact_duplicates_removed,
        "remaining_symbol_date_duplicates_removed": remaining_symbol_date_dups,
        "dropped_missing_ohlc": missing_ohlc_count,
        "dropped_non_positive_prices": non_positive_count,
        "dropped_ohlc_relationship_violations": ohlc_violation_count,
        "missing_or_negative_volume_filled_zero": volume_filled_count,
        "symbols": {
            sym: {
                "rows": int(len(sub)),
                "start_date": sub["date"].min().strftime("%Y-%m-%d"),
                "end_date": sub["date"].max().strftime("%Y-%m-%d"),
            }
            for sym, sub in df.groupby("symbol")
        },
    }
    return df, summary


if __name__ == "__main__":
    cleaned_df, info = load_and_clean_data(Path(__file__).parent / "prices.csv")
    print("Cleaning Summary:")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print("\nFirst 5 cleaned rows:")
    print(cleaned_df.head().to_string(index=False))
