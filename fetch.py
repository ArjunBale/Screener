import pandas as pd, yfinance as yf
from pathlib import Path

PRICES = Path("data/prices.parquet")

def download(tickers, start):
    raw = yf.download(tickers, start=start, auto_adjust=True,
                      group_by="ticker", threads=False, progress=False)
    frames = []
    for t in tickers:
        try:
            d = raw[t][["Close", "Low", "Volume"]].dropna()
        except KeyError:
            continue
        d["ticker"] = t
        frames.append(d.reset_index())
    return pd.concat(frames) if frames else pd.DataFrame()

def update_prices(tickers):
    if PRICES.exists():
        old = pd.read_parquet(PRICES)
        # re-fetch the last 10 days so splits/adjustments get corrected
        start = old["Date"].max() - pd.Timedelta(days=10)
        new = download(tickers, start.strftime("%Y-%m-%d"))
        # drop the overlap from old, then append the fresh data
        old = old[old["Date"] < start]
        df = pd.concat([old, new])
    else:
        df = download(tickers, (pd.Timestamp.today() - pd.DateOffset(years=3)).strftime("%Y-%m-%d"))
    df = df.drop_duplicates(["ticker", "Date"]).sort_values(["ticker", "Date"])
    df.to_parquet(PRICES)
    return df