#!/usr/bin/env python3
"""
Alpaca historical US stock OHLCV pilot: NVDA, INTC, AAPL.

Credentials (do not hard-code / share):
  APCA_API_KEY_ID
  APCA_API_SECRET_KEY

Examples:
  python alpaca_stock_pilot.py
  python alpaca_stock_pilot.py --start 2021-01-01 --end 2025-12-31 --interval 5
  python alpaca_stock_pilot.py --all-history --interval 5
  python alpaca_stock_pilot.py --interval 1 --tickers NVDA AAPL INTC
  python alpaca_stock_pilot.py --shares-file shares.csv

The default retrieves recent data, but retains only the latest five complete trading
sessions per symbol for pilot output. A custom date range or --all-history saves
all dates in the requested interval.
"""

from __future__ import annotations
import argparse
import os
import sys
import time
from datetime import date, datetime, timedelta, time as clock_time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

NY = ZoneInfo("America/New_York")
ENDPOINT = "https://data.alpaca.markets/v2/stocks"
DATA_COLUMNS = ["symbol", "timestamp_utc", "timestamp_ny", "date", "open", "high", "low", "close", "volume", "trade_count", "vwap", "feed", "adjustment"]


def args_parser():
    p = argparse.ArgumentParser(description="Fetch Alpaca SIP bars and evaluate intraday stock volatility")
    p.add_argument("--tickers", nargs="+", default=["NVDA", "INTC", "AAPL"])
    p.add_argument("--start", type=date.fromisoformat, help="Start date inclusive (YYYY-MM-DD); requires --end or defaults to yesterday NY time")
    p.add_argument("--end", type=date.fromisoformat, help="Last date inclusive (YYYY-MM-DD)")
    p.add_argument("--all-history", action="store_true", help="Ask for history starting 2016-01-04 (may be large)")
    p.add_argument("--interval", type=int, choices=[1, 5, 15], default=5, help="Intraday bar minutes (default: 5)")
    p.add_argument("--feed", choices=["sip", "iex"], default="sip")
    p.add_argument("--sessions", type=int, default=5, help="Last N completed sessions for default pilot")
    p.add_argument("--shares-file", type=Path, help="Optional CSV: symbol,date,shares_outstanding (historical observed shares)")
    p.add_argument("--out", type=Path, default=Path("alpaca_output"))
    return p.parse_args()


def get_credentials():
    key = ""
    secret = ""
    if not key or not secret:
        sys.exit("Missing credentials. Set APCA_API_KEY_ID and APCA_API_SECRET_KEY in environment variables.")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def request_json(session, url, params):
    for attempt in range(6):
        try:
            response = session.get(url, params=params, timeout=90)
        except requests.RequestException as exc:
            if attempt == 5:
                raise RuntimeError("Alpaca network request failed") from exc
            time.sleep(min(2**attempt, 20))
            continue
        if response.status_code in (429, 500, 502, 503, 504):
            if attempt == 5:
                raise RuntimeError(f"Alpaca HTTP {response.status_code}: {response.text[:250]}")
            try:
                delay = float(response.headers.get("Retry-After", min(2**attempt, 20)))
            except ValueError:
                delay = min(2**attempt, 20)
            time.sleep(min(max(delay, 1), 60))
            continue
        if response.status_code >= 400:
            detail = response.text[:450]
            raise RuntimeError(
                f"Alpaca HTTP {response.status_code}: {detail}\n"
                "Check key/secret, request end date (must be >15 min old for free SIP), "
                "and your account's historical feed permissions. "
                "Do not silently substitute IEX for SIP."
            )
        return response.json()
    raise RuntimeError("Unexpected request retries exhausted")


def chunks(start_date, end_exclusive, days):
    current = start_date
    while current < end_exclusive:
        finish = min(end_exclusive, current + timedelta(days=days))
        yield current, finish
        current = finish


def fetch_bars(session, symbol, start, end_exclusive, timeframe, feed, adjustment="split"):
    """Historical single-symbol endpoint, fully paginated; date boundaries in NY time."""
    url = f"{ENDPOINT}/{symbol}/bars"
    records = []
    # 1-minute: one week/chunk limits response size; 5-minute: roughly a month/chunk.
    chunk_days = 7 if timeframe == "1Min" else 30 if timeframe in ("5Min", "15Min") else 90
    for lo, hi in chunks(start, end_exclusive, chunk_days):
        params = {
            "timeframe": timeframe,
            "start": datetime.combine(lo, clock_time.min, NY).isoformat(),
            "end": datetime.combine(hi, clock_time.min, NY).isoformat(),
            "feed": feed,
            "adjustment": adjustment,
            "limit": 10000,
            "sort": "asc",
        }
        while True:
            resp = request_json(session, url, params)
            records.extend(resp.get("bars") or [])
            token = resp.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
    if not records:
        return pd.DataFrame(columns=DATA_COLUMNS)
    df = pd.DataFrame.from_records(records)
    df = df.rename(columns={"t": "timestamp_utc", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "n": "trade_count", "vw": "vwap"})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")
    df["timestamp_ny"] = df["timestamp_utc"].dt.tz_convert(NY)
    df["date"] = df["timestamp_ny"].dt.strftime("%Y-%m-%d")
    df["symbol"] = symbol
    df["feed"] = feed
    df["adjustment"] = adjustment
    for col in DATA_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[DATA_COLUMNS].reset_index(drop=True)


def regular_hours(df):
    if df.empty:
        return df.copy()
    # Bar timestamps indicate the beginning of each interval.
    hhmm = df["timestamp_ny"].dt.hour * 60 + df["timestamp_ny"].dt.minute
    return df[(hhmm >= 9 * 60 + 30) & (hhmm < 16 * 60)].copy()


def metrics_for_one_day(df):
    """Use first bar open and each interval close; never cross overnight gaps."""
    df = df.sort_values("timestamp_utc")
    p = np.r_[float(df.iloc[0]["open"]), df["close"].to_numpy(float)]
    if np.any(~np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("Invalid prices in day's intraday bars")
    changes = np.diff(p)
    log_returns = np.diff(np.log(p))
    total_distance = np.abs(changes).sum()
    net_distance = abs(p[-1] - p[0])
    return {
        "bar_count": len(df),
        "first_bar_open": p[0],
        "last_bar_close": p[-1],
        "intraday_volume": int(df["volume"].sum()),
        "sampled_high": float(df["high"].max()),
        "sampled_low": float(df["low"].min()),
        "realized_volatility_pct": 100 * float(np.sqrt(np.square(log_returns).sum())),
        "oscillatory_movement_pct": 100 * float(max(0, total_distance - net_distance) / p[0]),
        "efficiency_ratio": float(net_distance / total_distance) if total_distance > 0 else np.nan,
        "high_low_range_pct": 100 * (float(df["high"].max()) - float(df["low"].min())) / p[0],
        "net_move_pct": 100 * (p[-1] / p[0] - 1),
        "hourly_interval_count": len(df),
    }


def daily_intraday_metrics(bars, interval):
    if bars.empty:
        return pd.DataFrame()
    results = []
    for (symbol, trading_day), group in bars.groupby(["symbol", "date"], sort=True):
        vals = metrics_for_one_day(group)
        results.append({"symbol": symbol, "date": trading_day, **vals})
    df = pd.DataFrame(results)
    df["expected_bars_full_session"] = 390 // interval
    df["regular_session_bar_coverage"] = df["bar_count"] / df["expected_bars_full_session"]
    # Early-close exchange sessions have fewer than 390 minutes; inspect low coverage rather than deleting them.
    return df


def attach_daily_bars(metrics, daily):
    if metrics.empty:
        return metrics
    cols = ["symbol", "date", "open", "high", "low", "close", "volume"]
    daily_small = daily[cols].rename(columns={"open": "daily_open", "high": "daily_high", "low": "daily_low", "close": "daily_close", "volume": "daily_volume"})
    # RVOL computed from the *preceding* 20 trading sessions, never including current date.
    daily_small = daily_small.sort_values(["symbol", "date"])
    daily_small["adv20_previous"] = daily_small.groupby("symbol")["daily_volume"].transform(lambda s: s.shift(1).rolling(window=20, min_periods=20).mean())
    daily_small["rvol20"] = daily_small["daily_volume"] / daily_small["adv20_previous"]
    out = metrics.merge(daily_small, how="left", on=["symbol", "date"], validate="1:1")
    out["intraday_to_daily_volume_ratio"] = out["intraday_volume"] / out["daily_volume"]
    return out


def attach_shares(df, shares_file, raw_daily):
    """Use historical *raw* close and shares count known as of each day."""
    df = df.copy()
    if shares_file is None:
        df["historical_shares_outstanding"] = np.nan
        df["shares_asof_date"] = pd.NaT
        df["market_cap_usd"] = np.nan
        return df
    shares = pd.read_csv(shares_file)
    needed = {"symbol", "date", "shares_outstanding"}
    if not needed.issubset(shares.columns):
        raise ValueError("Shares file must have columns: symbol,date,shares_outstanding")
    shares["date"] = pd.to_datetime(shares["date"])
    shares["shares_outstanding"] = pd.to_numeric(shares["shares_outstanding"], errors="raise")
    raw_close = raw_daily[["symbol", "date", "close"]].rename(columns={"close": "raw_daily_close"})
    base = df.merge(raw_close, on=["symbol", "date"], how="left", validate="1:1")
    pieces = []
    for symbol, part in base.groupby("symbol", sort=False):
        hist = shares[shares["symbol"] == symbol][["date", "shares_outstanding"]].sort_values("date")
        work = part.copy()
        work["join_date"] = pd.to_datetime(work["date"])
        if hist.empty:
            work["historical_shares_outstanding"] = np.nan
            work["shares_asof_date"] = pd.NaT
            work["market_cap_usd"] = np.nan
            pieces.append(work)
            continue
        hist = hist.rename(columns={"date": "shares_asof_date"})
        work = pd.merge_asof(
            work.sort_values("join_date"),
            hist.sort_values("shares_asof_date"),
            left_on="join_date", right_on="shares_asof_date", direction="backward"
        )
        work["historical_shares_outstanding"] = work["shares_outstanding"]
        work["market_cap_usd"] = work["raw_daily_close"] * work["shares_outstanding"]
        work = work.drop(columns=["shares_outstanding"])
        pieces.append(work)
    result = pd.concat(pieces, ignore_index=True).drop(columns=["join_date", "raw_daily_close"])
    return result


def main():
    a = args_parser()
    if a.all_history and a.start:
        sys.exit("Use either --all-history or --start, not both")
    completed_through = datetime.now(NY).date() - timedelta(days=1)
    start = date(2016, 1, 4) if a.all_history else (a.start or completed_through - timedelta(days=64))
    end = a.end or completed_through
    if end < start:
        sys.exit("--end cannot be earlier than --start")
    # Ensure end exclusive before today; using the day's midnight avoids incomplete candles.
    if end >= datetime.now(NY).date():
        sys.exit("Choose an --end date before the current New York date (no partial session in this pilot)")
    end_exclusive = end + timedelta(days=1)
    symbols = list(dict.fromkeys(s.upper().strip() for s in a.tickers))
    a.out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(get_credentials())
    print(f"Request: {symbols} {start}..{end} {a.interval}Min feed={a.feed}, split-adjusted prices/volumes")
    if a.feed == "iex":
        print("WARNING: IEX is a single exchange; its volume is NOT representative of total US-market volume.")
    intraday_list, daily_list, raw_daily_list = [], [], []
    timeframe = f"{a.interval}Min"
    daily_start = start - timedelta(days=47)  # Enough for 20 prior US sessions including holidays.
    for symbol in symbols:
        print(f"Fetching {symbol} intraday...")
        intraday_list.append(fetch_bars(session, symbol, start, end_exclusive, timeframe, a.feed, "split"))
        print(f"Fetching {symbol} daily for RVOL20...")
        daily_list.append(fetch_bars(session, symbol, daily_start, end_exclusive, "1Day", a.feed, "split"))
        if a.shares_file:
            raw_daily_list.append(fetch_bars(session, symbol, start, end_exclusive, "1Day", a.feed, "raw"))
    intraday = pd.concat(intraday_list, ignore_index=True)
    daily = pd.concat(daily_list, ignore_index=True)
    if intraday.empty:
        sys.exit("No intraday bars returned. Check time range, symbols, feed, and account access.")
    filtered = regular_hours(intraday)
    if filtered.empty:
        sys.exit("No US regular-session bars returned. Check timestamps/feed.")
    # Default pilot: keep latest N trading sessions for each symbol.
    pilot = not (a.start or a.end or a.all_history)
    if pilot:
        valid_dates = sorted(set(filtered["date"].unique()))[-a.sessions:]
        filtered = filtered[filtered["date"].isin(valid_dates)].copy()
        print("Pilot sessions:", ", ".join(valid_dates))
    intraday_out = filtered.sort_values(["symbol", "timestamp_utc"])
    metrics = attach_daily_bars(daily_intraday_metrics(intraday_out, a.interval), daily)
    raw_daily = pd.concat(raw_daily_list, ignore_index=True) if raw_daily_list else pd.DataFrame()
    metrics = attach_shares(metrics, a.shares_file, raw_daily)
    metrics = metrics.sort_values(["symbol", "date"]).reset_index(drop=True)
    intraday_out.to_csv(a.out / "alpaca_intraday.csv", index=False)
    metrics.to_csv(a.out / "alpaca_daily_metrics.csv", index=False)
    daily.to_csv(a.out / "alpaca_daily_history.csv", index=False)
    summary = (metrics.groupby("symbol")
               .agg(sessions=("date", "count"), average_realized_volatility_pct=("realized_volatility_pct", "mean"),
                    average_oscillatory_movement_pct=("oscillatory_movement_pct", "mean"),
                    average_efficiency_ratio=("efficiency_ratio", "mean"),
                    average_rvol20=("rvol20", "mean"),
                    mean_intraday_to_daily_volume_ratio=("intraday_to_daily_volume_ratio", "mean"))
               .reset_index())
    summary.to_csv(a.out / "alpaca_summary.csv", index=False)
    print("\n--- Pilot summary ---")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n--- Data coverage ---")
    print(metrics[["symbol", "date", "bar_count", "regular_session_bar_coverage", "intraday_to_daily_volume_ratio", "rvol20"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved CSVs under {a.out.resolve()}")
    print("Note: Alpaca does not provide historical shares outstanding; market cap remains blank unless --shares-file supplied.")


if __name__ == "__main__":
    main()
