import gzip, json
from datetime import date, datetime, timedelta, timezone
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))

# ---------- data ----------
def instruments():
    url = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
    rows = json.loads(gzip.decompress(requests.get(url, timeout=60).content))
    return {r["trading_symbol"]: r["instrument_key"] for r in rows
            if r.get("segment") == "NSE_EQ" and r.get("instrument_type") in ("EQ", "BE")}

def candles(key, tf):
    unit, start, step = ("days", date(2005, 1, 1), 3000) if tf == "Daily" else ("hours", date(2022, 1, 1), 80)
    out = []
    while start <= date.today():
        end = min(start + timedelta(days=step), date.today())
        url = f"https://api.upstox.com/v3/historical-candle/{quote(key)}/{unit}/1/{end}/{start}"
        r = requests.get(url, headers={"Accept": "application/json"}, timeout=60)
        r.raise_for_status()
        out += r.json()["data"]["candles"]
        start = end + timedelta(days=1)
    now = datetime.now(IST)
    if tf == "Daily" and (now.hour, now.minute) >= (15, 45):  # today's finished candle
        url = f"https://api.upstox.com/v3/historical-candle/intraday/{quote(key)}/days/1"
        r = requests.get(url, headers={"Accept": "application/json"}, timeout=60)
        r.raise_for_status()
        out += r.json()["data"]["candles"]
    df = pd.DataFrame([c[:5] for c in out], columns=["time", "open", "high", "low", "close"])
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)

# ---------- indicators and strategies ----------
def sma(s, n): return s.rolling(n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False, min_periods=n).mean()

def rsi(s, n):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / down)

def hold(buy, sell):
    """1 from a buy signal until a sell signal."""
    s = pd.Series(np.nan, index=buy.index)
    s[buy] = 1
    s[sell] = 0
    return s.ffill().fillna(0)

WHY = {
    "SMA crossover": "Rides long trends. Tends to lose in sideways markets.",
    "EMA crossover": "Like SMA crossover but reacts faster, so more false signals.",
    "Price vs EMA": "Stays in while the trend is intact.",
    "Channel breakout": "A new high can mean fresh demand; a new low says it has faded.",
    "RSI dip": "Buys short-term panic expecting a bounce.",
    "RSI dip in uptrend": "Buys weakness only while the long trend is up.",
    "Bollinger reversion": "Buys an unusually low price, sells back at the average.",
    "Bollinger breakout": "Buys an unusually strong move, sells when it cools.",
    "MACD": "Follows shifts in momentum.",
    "Momentum": "Assumes recent strength continues.",
    "Stochastic": "Buys near the bottom of the recent range, sells near the top.",
}

def strategies(df):
    """Yield (family, name, buy rule, sell rule, position, indicator values)."""
    c, h, l = df.close, df.high, df.low

    def make(fam, name, buy_txt, sell_txt, buy, sell, **ind):
        return fam, name, buy_txt, sell_txt, hold(buy, sell), ind

    for fam, f, tag in (("SMA crossover", sma, "SMA"), ("EMA crossover", ema, "EMA")):
        for a in (5, 10, 20, 50):
            for b in (30, 50, 100, 150, 200):
                if b >= 2 * a:
                    x, y = f(c, a), f(c, b)
                    yield make(fam, f"{tag} {a}/{b}", f"{tag}{a} is above {tag}{b}", f"{tag}{a} is below {tag}{b}",
                               x > y, x < y, **{f"{tag}{a}": x, f"{tag}{b}": y})
    for n in (20, 50, 100, 150, 200, 220):
        e = ema(c, n)
        for band in (0, 2):
            yield make("Price vs EMA", f"EMA{n}, {band}% band", f"close is more than {band}% above EMA{n}",
                       f"close is more than {band}% below EMA{n}",
                       c > e * (1 + band / 100), c < e * (1 - band / 100), **{f"EMA{n}": e})
    for a in (10, 20, 55, 100, 252):
        for b in (5, 10, 20, 50):
            if b < a:
                top, bot = h.rolling(a).max().shift(), l.rolling(b).min().shift()
                yield make("Channel breakout", f"Breakout {a}/{b}", f"close is above the highest high of the previous {a} candles",
                           f"close is below the lowest low of the previous {b} candles",
                           c > top, c < bot, **{f"{a}-high": top, f"{b}-low": bot})
    for n in (2, 7, 14):
        r = rsi(c, n)
        for lo in (10, 20, 30, 40):
            for hi in (55, 70):
                yield make("RSI dip", f"RSI{n} {lo}/{hi}", f"RSI({n}) is below {lo}", f"RSI({n}) is above {hi}",
                           r < lo, r > hi, **{f"RSI{n}": r})
                t = sma(c, 200)
                yield make("RSI dip in uptrend", f"RSI{n} {lo}/{hi} + SMA200", f"RSI({n}) is below {lo} and close is above SMA200",
                           f"RSI({n}) is above {hi}", (r < lo) & (c > t), r > hi, **{f"RSI{n}": r, "SMA200": t})
    for n in (10, 20, 50):
        m, sd = sma(c, n), c.rolling(n).std(ddof=0)
        for k in (1.5, 2, 2.5):
            low, up = m - k * sd, m + k * sd
            yield make("Bollinger reversion", f"BB reversion {n}, {k}", f"close is below the lower band ({n}, {k})",
                       f"close is above SMA{n}", c < low, c > m, lower=low, middle=m)
            yield make("Bollinger breakout", f"BB breakout {n}, {k}", f"close is above the upper band ({n}, {k})",
                       f"close is below SMA{n}", c > up, c < m, upper=up, middle=m)
    for a, b, s in ((12, 26, 9), (5, 35, 5), (8, 21, 5), (19, 39, 9)):
        line = ema(c, a) - ema(c, b)
        sig = ema(line, s)
        yield make("MACD", f"MACD {a},{b},{s}", "MACD line is above its signal line", "MACD line is below its signal line",
                   line > sig, line < sig, MACD=line, Signal=sig)
    for n in (10, 20, 50, 100, 200):
        roc = (c / c.shift(n) - 1) * 100
        for th in (0, 5):
            yield make("Momentum", f"Momentum {n}, {th}%", f"the {n}-candle change is above {th}%",
                       f"the {n}-candle change is below 0%", roc > th, roc < 0, **{f"change{n} %": roc})
    for n in (9, 14, 21):
        ll, hh = l.rolling(n).min(), h.rolling(n).max()
        k = 100 * (c - ll) / (hh - ll)
        for lo, hi in ((10, 80), (20, 80), (30, 70)):
            yield make("Stochastic", f"Stoch {n} {lo}/{hi}", f"%K({n}) is below {lo}", f"%K({n}) is above {hi}",
                       k < lo, k > hi, **{f"%K{n}": k})

# ---------- testing ----------
def stats(ret, pos, time, a, b):
    r, p = ret[a:b], pos[a:b]
    eq = np.cumprod(1 + r)
    years = max((time.iloc[b - 1] - time.iloc[a]).days / 365.25, 0.1)
    dd = (eq / np.maximum(np.maximum.accumulate(eq), 1) - 1).min()
    cagr = eq[-1] ** (1 / years) - 1
    trades = int((np.diff(p, prepend=0) == 1).sum())
    return {"Return %": (eq[-1] - 1) * 100, "Yearly %": cagr * 100, "Max fall %": dd * 100,
            "Trades": trades, "score": cagr / max(abs(dd), 0.05)}

def best_of(ids, rets, poss, time, a, b, min_trades):
    scored = [(stats(rets[i], poss[i], time, a, b), i) for i in ids]
    ok = [(s["score"], i) for s, i in scored if s["Trades"] >= min_trades]
    return [i for _, i in sorted(ok, reverse=True)]

def trade_log(df, pos, ind):
    rows, entry = [], None
    for i in range(1, len(df)):
        if pos[i] == 1 and pos[i - 1] == 0:
            entry = i
        elif entry is not None and pos[i] == 0:
            rows.append((entry, i, df.open[i], "Closed"))
            entry = None
    if entry is not None:
        rows.append((entry, len(df) - 1, df.close.iloc[-1], "Open"))
    out = []
    for i, j, price, status in rows:
        row = {"Buy signal": df.time[i - 1], "Bought at": df.time[i], "Buy price": df.open[i],
               "Sold at": df.time[j], "Sell price": price,
               "Profit %": (price / df.open[i] - 1) * 100, "Status": status,
               "Close on signal": df.close[i - 1]}
        row.update({f"{k} on signal": v.iloc[i - 1] for k, v in ind.items()})
        out.append(row)
    return pd.DataFrame(out).round(2)

