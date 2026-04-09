"""
clean_data.py — Phase 1: Data Cleaning Script
Project: Retail Sales 360
Input  : data/online_retail_II.csv
Output : data/online_retail_clean.csv

Usage:
    python scripts/clean_data.py
    python scripts/clean_data.py --input data/online_retail_II.csv --output data/online_retail_clean.csv
"""

import pandas as pd
import numpy as np
import argparse
import os
import sys


# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_INPUT  = '../data/online_retail_II.csv'
DEFAULT_OUTPUT = '../data/online_retail_clean.csv'
CHARTS_DIR     = '../charts'


# ── Helpers ───────────────────────────────────────────────────────────────────
def log(msg: str, indent: int = 0) -> None:
    prefix = '  ' * indent
    print(f"{prefix}{msg}")


def section(title: str) -> None:
    print(f"\n{'─'*50}")
    print(f"  {title}")
    print(f"{'─'*50}")


def remove_outliers_iqr(df: pd.DataFrame, column: str, factor: float = 3.0) -> pd.DataFrame:
    """Remove outliers using IQR method with a given fence factor."""
    Q1  = df[column].quantile(0.25)
    Q3  = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - factor * IQR
    upper = Q3 + factor * IQR
    before = len(df)
    df = df[(df[column] >= lower) & (df[column] <= upper)]
    removed = before - len(df)
    log(f"Outliers removed from '{column}': {removed:,}  (range kept: {lower:.2f} – {upper:.2f})", indent=1)
    return df


# ── Main pipeline ─────────────────────────────────────────────────────────────
def clean(input_path: str, output_path: str) -> pd.DataFrame:

    # ── 1. Load ───────────────────────────────────────────────────────────────
    section("Step 1 — Load dataset")
    if not os.path.exists(input_path):
        print(f"ERROR: File not found → {input_path}")
        sys.exit(1)

    df = pd.read_csv(input_path, encoding='unicode_escape')
    log(f"Loaded   : {input_path}")
    log(f"Shape    : {df.shape[0]:,} rows × {df.shape[1]} cols")
    log(f"Columns  : {list(df.columns)}")

    # ── 2. Rename columns ─────────────────────────────────────────────────────
    section("Step 2 — Rename columns")
    rename_map = {}
    if 'Customer ID' in df.columns:
        rename_map['Customer ID'] = 'CustomerID'
    if 'Invoice' in df.columns:
        rename_map['Invoice'] = 'InvoiceNo'
    if 'Price' in df.columns:
        rename_map['Price'] = 'UnitPrice'

    df.rename(columns=rename_map, inplace=True)
    log(f"Renamed  : {rename_map}")
    log(f"Columns now: {list(df.columns)}")

    # ── 3. Fix data types ─────────────────────────────────────────────────────
    section("Step 3 — Fix data types")
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    df['InvoiceNo']   = df['InvoiceNo'].astype(str)
    df['CustomerID']  = df['CustomerID'].astype(str)
    df['StockCode']   = df['StockCode'].astype(str)
    log(f"InvoiceDate → datetime")
    log(f"InvoiceNo   → string")
    log(f"CustomerID  → string")
    log(f"Date range  : {df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}")

    # ── 4. Handle missing values ──────────────────────────────────────────────
    section("Step 4 — Handle missing values")
    log(f"Null counts before:", indent=0)
    for col, n in df.isnull().sum().items():
        if n > 0:
            log(f"{col}: {n:,}", indent=1)

    before = len(df)
    df = df[df['CustomerID'] != 'nan']
    log(f"\nDropped (missing CustomerID) : {before - len(df):,} rows")

    df['Description'] = df['Description'].fillna('Unknown')
    log(f"Filled  (missing Description): replaced with 'Unknown'")
    log(f"Nulls remaining: {df.isnull().sum().sum()}")

    # ── 5. Remove duplicates ──────────────────────────────────────────────────
    section("Step 5 — Remove duplicates")
    before = len(df)
    df = df.drop_duplicates()
    log(f"Duplicate rows removed : {before - len(df):,}")
    log(f"Rows remaining         : {len(df):,}")

    # ── 6. Remove cancellations ───────────────────────────────────────────────
    section("Step 6 — Remove cancellations (C-invoices)")
    before = len(df)
    df = df[~df['InvoiceNo'].str.startswith('C')]
    log(f"Cancellation rows removed : {before - len(df):,}")
    log(f"Rows remaining            : {len(df):,}")

    # ── 7. Remove negative & zero values ──────────────────────────────────────
    section("Step 7 — Remove negative & zero Quantity/UnitPrice")
    before = len(df)
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    log(f"Rows removed  : {before - len(df):,}")
    log(f"Rows remaining: {len(df):,}")
    log(f"Min Quantity  : {df['Quantity'].min()}")
    log(f"Min UnitPrice : {df['UnitPrice'].min()}")

    # ── 8. Remove outliers ────────────────────────────────────────────────────
    section("Step 8 — Remove outliers (IQR × 3)")
    before = len(df)
    df = remove_outliers_iqr(df, 'Quantity')
    df = remove_outliers_iqr(df, 'UnitPrice')
    log(f"Total outlier rows removed : {before - len(df):,}")
    log(f"Rows remaining             : {len(df):,}")

    # ── 9. Feature engineering ────────────────────────────────────────────────
    section("Step 9 — Feature engineering")
    df['TotalPrice'] = (df['Quantity'] * df['UnitPrice']).round(2)
    df['Year']       = df['InvoiceDate'].dt.year
    df['Month']      = df['InvoiceDate'].dt.month
    df['MonthName']  = df['InvoiceDate'].dt.strftime('%b')
    df['DayOfWeek']  = df['InvoiceDate'].dt.day_name()
    df['Hour']       = df['InvoiceDate'].dt.hour
    df['YearMonth']  = df['InvoiceDate'].dt.to_period('M').astype(str)

    new_cols = ['TotalPrice','Year','Month','MonthName','DayOfWeek','Hour','YearMonth']
    log(f"New columns added: {new_cols}")
    log(f"Total Revenue    : £{df['TotalPrice'].sum():,.2f}")

    # ── 10. Save output ───────────────────────────────────────────────────────
    section("Step 10 — Save clean dataset")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    size_kb = os.path.getsize(output_path) // 1024
    log(f"Saved to : {output_path}")
    log(f"File size: {size_kb:,} KB")

    # ── 11. Summary ───────────────────────────────────────────────────────────
    section("CLEANING SUMMARY")
    log(f"Final shape       : {df.shape[0]:,} rows × {df.shape[1]} cols")
    log(f"Null values left  : {df.isnull().sum().sum()}")
    log(f"Duplicate rows    : {df.duplicated().sum()}")
    log(f"Date range        : {df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}")
    log(f"Unique customers  : {df['CustomerID'].nunique():,}")
    log(f"Unique products   : {df['StockCode'].nunique():,}")
    log(f"Countries         : {df['Country'].nunique()}")
    log(f"Total Revenue     : £{df['TotalPrice'].sum():,.2f}")
    print()

    return df


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Clean the Online Retail II dataset.')
    parser.add_argument('--input',  default=DEFAULT_INPUT,  help='Path to raw CSV file')
    parser.add_argument('--output', default=DEFAULT_OUTPUT, help='Path to save clean CSV')
    args = parser.parse_args()

    print("\n" + "="*50)
    print("   RETAIL SALES 360 — DATA CLEANING SCRIPT")
    print("="*50)

    df_clean = clean(args.input, args.output)

    print("="*50)
    print("   DONE — Clean data ready for Phase 2 EDA")
    print("="*50 + "\n")
