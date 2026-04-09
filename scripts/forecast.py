"""
forecast.py — Phase 5: Sales Forecasting Script
Project: Retail Sales 360
Input  : data/online_retail_clean.csv
Output : data/forecast_output.csv

Usage:
    python scripts/forecast.py
    python scripts/forecast.py --input data/online_retail_clean.csv --weeks 13
"""

import pandas as pd
import numpy as np
import argparse
import os
import sys
import warnings
warnings.filterwarnings('ignore')


# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_INPUT   = '../data/online_retail_clean.csv'
DEFAULT_OUTPUT  = '../data/forecast_output.csv'
DEFAULT_WEEKS   = 13   # ~90 days
DEFAULT_CI      = 0.95
DEFAULT_COUNTRY = 'UK'


# ── Helpers ───────────────────────────────────────────────────────────────────
def log(msg, indent=0):
    print('  ' * indent + msg)

def section(title):
    print(f"\n{'─'*54}\n  {title}\n{'─'*54}")


# ── Forecast Pipeline ─────────────────────────────────────────────────────────
def run_forecast(input_path: str, weeks: int, output_path: str,
                 interval_width: float, country: str) -> pd.DataFrame:

    # Lazy import Prophet so script fails helpfully if not installed
    try:
        from prophet import Prophet
        from prophet.diagnostics import cross_validation
    except ImportError:
        print("ERROR: Prophet not installed. Run: pip install prophet")
        sys.exit(1)

    # 1. Load
    section("Step 1 — Load clean data")
    if not os.path.exists(input_path):
        print(f"ERROR: File not found → {input_path}")
        sys.exit(1)
    df = pd.read_csv(input_path, parse_dates=['InvoiceDate'])
    log(f"Loaded   : {input_path}")
    log(f"Shape    : {df.shape[0]:,} rows × {df.shape[1]} cols")
    log(f"Date range: {df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}")

    # 2. Aggregate weekly
    section("Step 2 — Aggregate to weekly time series")
    weekly = (
        df.set_index('InvoiceDate')
        .resample('W')['TotalPrice']
        .sum()
        .reset_index()
    )
    weekly.columns = ['Date', 'Revenue']
    weekly = weekly[weekly['Revenue'] > 0].reset_index(drop=True)
    log(f"Weekly data points : {len(weekly)}")
    log(f"Revenue range      : £{weekly['Revenue'].min():,.0f} – £{weekly['Revenue'].max():,.0f}")

    # 3. Prepare for Prophet
    section("Step 3 — Prepare Prophet input (log-transform)")
    prophet_df = weekly.rename(columns={'Date': 'ds', 'Revenue': 'y'})
    prophet_df['ds'] = pd.to_datetime(prophet_df['ds'])
    prophet_df['y']  = np.log1p(prophet_df['y'])
    log(f"Log-transformed y range: {prophet_df['y'].min():.2f} – {prophet_df['y'].max():.2f}")

    # 4. Build model
    section("Step 4 — Build & fit Prophet model")
    model = Prophet(
        yearly_seasonality      = True,
        weekly_seasonality      = True,
        daily_seasonality       = False,
        seasonality_mode        = 'additive',
        changepoint_prior_scale = 0.05,
        seasonality_prior_scale = 10,
        interval_width          = interval_width,
    )
    model.add_country_holidays(country_name=country)
    model.fit(prophet_df)
    log(f"Model fitted successfully")
    log(f"  Yearly seasonality : {model.yearly_seasonality}", indent=1)
    log(f"  Weekly seasonality : {model.weekly_seasonality}", indent=1)
    log(f"  Country holidays   : {country}", indent=1)
    log(f"  Confidence interval: {interval_width*100:.0f}%", indent=1)

    # 5. Forecast
    section(f"Step 5 — Generate {weeks}-week ({weeks*7}-day) forecast")
    future   = model.make_future_dataframe(periods=weeks, freq='W')
    forecast = model.predict(future)

    # Reverse log-transform
    forecast['yhat']       = np.expm1(forecast['yhat'])
    forecast['yhat_lower'] = np.expm1(forecast['yhat_lower'])
    forecast['yhat_upper'] = np.expm1(forecast['yhat_upper'])

    last_date    = prophet_df['ds'].max()
    future_only  = forecast[forecast['ds'] > last_date][
        ['ds','yhat','yhat_lower','yhat_upper']
    ].copy()
    future_only.columns = ['Date','Forecast_Revenue','Lower_CI','Upper_CI']

    for col in ['Forecast_Revenue','Lower_CI','Upper_CI']:
        future_only[col] = future_only[col].round(2)

    log(f"Forecast period: {future_only['Date'].min().date()} → {future_only['Date'].max().date()}")
    log(f"Weeks generated: {len(future_only)}")
    log(f"Total forecasted revenue: £{future_only['Forecast_Revenue'].sum():,.0f}")
    log(f"Peak week            : {future_only.loc[future_only['Forecast_Revenue'].idxmax(), 'Date'].date()}  (£{future_only['Forecast_Revenue'].max():,.0f})")

    # 6. Cross-validation
    section("Step 6 — Cross-validation (quick)")
    total_days = (prophet_df['ds'].max() - prophet_df['ds'].min()).days
    initial    = f'{int(total_days * 0.7)} days'
    horizon    = '28 days'
    period     = '28 days'
    log(f"Initial: {initial}  |  Horizon: {horizon}  |  Period: {period}")

    try:
        df_cv = cross_validation(model, initial=initial, period=period, horizon=horizon)
        df_cv['y']    = np.expm1(df_cv['y'])
        df_cv['yhat'] = np.expm1(df_cv['yhat'])
        mae  = abs(df_cv['y'] - df_cv['yhat']).mean()
        mape = (abs(df_cv['y'] - df_cv['yhat']) / df_cv['y'] * 100).mean()
        rmse = np.sqrt(((df_cv['y'] - df_cv['yhat'])**2).mean())
        log(f"\nModel performance:")
        log(f"  MAE  : £{mae:,.0f}", indent=1)
        log(f"  RMSE : £{rmse:,.0f}", indent=1)
        log(f"  MAPE : {mape:.1f}%  →  Accuracy ~{100-mape:.1f}%", indent=1)
    except Exception as e:
        log(f"Cross-validation skipped: {e}")

    # 7. Save
    section("Step 7 — Save forecast output")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    future_only.to_csv(output_path, index=False)
    log(f"Saved: {output_path}  ({len(future_only)} rows)")

    # Print forecast table
    print()
    print(future_only.to_string(index=False))

    return future_only


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Forecast retail revenue using Prophet.')
    parser.add_argument('--input',   default=DEFAULT_INPUT,   help='Path to clean CSV')
    parser.add_argument('--output',  default=DEFAULT_OUTPUT,  help='Path for forecast CSV')
    parser.add_argument('--weeks',   default=DEFAULT_WEEKS, type=int, help='Weeks to forecast')
    parser.add_argument('--ci',      default=DEFAULT_CI,    type=float, help='Confidence interval (0–1)')
    parser.add_argument('--country', default=DEFAULT_COUNTRY, help='Holiday country code (UK, US...)')
    args = parser.parse_args()

    print("\n" + "="*54)
    print("   RETAIL SALES 360 — FORECASTING SCRIPT")
    print("="*54)

    forecast_df = run_forecast(args.input, args.weeks, args.output, args.ci, args.country)

    print("\n" + "="*54)
    print("   DONE — Forecast saved to data/forecast_output.csv")
    print("="*54 + "\n")
