"""Single-stock strategy finder. Long only, no costs. Signal on a candle's close, trade at the next open."""
import gzip, json
from datetime import date, timedelta
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ---------- data ----------
@st.cache_data(ttl=86400)
def instruments():
    url = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
    rows = json.loads(gzip.decompress(requests.get(url, timeout=60).content))
    return {r["trading_symbol"]: r["instrument_key"] for r in rows
            if r.get("segment") == "NSE_EQ" and r.get("instrument_type") in ("EQ", "BE")}

@st.cache_data(ttl=3600, show_spinner="Downloading candles...")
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

# ---------- page ----------
st.title("Strategy Finder")
symbol = st.text_input("NSE symbol", "RELIANCE").strip().upper()
tf = st.radio("Candles", ["Daily", "Hourly"], horizontal=True)

if st.button("Find best strategy"):
    st.session_state.run = (symbol, tf)
if "run" not in st.session_state:
    st.stop()
symbol, tf = st.session_state.run

keys = instruments()
if symbol not in keys:
    st.error("Symbol not found on NSE.")
    st.stop()
df = candles(keys[symbol], tf)
n = len(df)
if n < 750:
    st.error(f"Only {n} candles. That is too little history to test reliably.")
    st.stop()

jumps = df[(df.open / df.close.shift() - 1).abs() > 0.3]
if len(jumps):
    st.warning("Price gaps above 30% on: " + ", ".join(jumps.time.dt.strftime("%d %b %Y")) +
               ". Check for an unadjusted split or bonus before trusting any result.")

with st.spinner("Testing strategies..."):
    all_s = list(strategies(df))
    step_ret = (df.open.shift(-1) / df.open - 1).fillna(0).to_numpy()
    poss = [s[4].shift(1).fillna(0).to_numpy() for s in all_s]
    rets = [p * step_ret for p in poss]
    market = np.ones(n)

    a, b = int(n * 0.6), int(n * 0.8)
    short = best_of(range(len(all_s)), rets, poss, df.time, 0, a, 8)[:20]
    final = best_of(short, rets, poss, df.time, a, b, 3)
if not final:
    st.error("No strategy traded often enough to judge.")
    st.stop()
win = final[0]
fam, name, buy_txt, sell_txt, signal, ind = all_s[win]
periods = [("1. Shortlisting (first 60%)", 0, a), ("2. Picking (next 20%)", a, b), ("3. Unseen check (last 20%)", b, n)]

st.header(f"Best: {name}")
st.caption(f"{len(all_s)} strategies tested, {len(short)} shortlisted. No brokerage or taxes.")
rows = []
for label, x, y in periods:
    s, h = stats(rets[win], poss[win], df.time, x, y), stats(step_ret, market, df.time, x, y)
    rows.append({"Period": label, "From": df.time[x].date(), "To": df.time[y - 1].date(),
                 "Strategy %": s["Return %"], "Buy and hold %": h["Return %"],
                 "Strategy max fall %": s["Max fall %"], "Hold max fall %": h["Max fall %"], "Trades": s["Trades"]})
st.dataframe(pd.DataFrame(rows).round(1), hide_index=True)

last = rows[-1]
if last["Strategy %"] <= 0:
    st.error("Verdict: weak. It made no money on unseen data.")
elif last["Strategy %"] <= last["Buy and hold %"]:
    st.warning("Verdict: it made money on unseen data but did not beat simply holding the stock.")
else:
    st.success("Verdict: it beat buy and hold on unseen data. Encouraging, not proof.")
if last["Trades"] < 10:
    st.info("Fewer than 10 trades in the unseen period, so the evidence is thin.")

st.subheader("The rules")
st.markdown(f"**Buy** at the next candle's open when {buy_txt}.\n\n**Sell** at the next candle's open when {sell_txt}.\n\n"
            f"**Why it might work:** {WHY[fam]} This is a possible explanation, not a proven cause.")
st.metric("Position the rules say you should have now", "Holding" if signal.iloc[-1] else "Out")

st.subheader("Evidence")
curve = pd.DataFrame({"Strategy": np.cumprod(1 + rets[win]), "Buy and hold": np.cumprod(1 + step_ret)}, index=df.time)
st.line_chart(curve)
growth = pd.DataFrame({"Strategy %": 1 + rets[win], "Buy and hold %": 1 + step_ret})
st.write("Year by year")
st.dataframe(((growth.groupby(df.time.dt.year).prod() - 1) * 100).round(1))

st.write("Shortlist (ranked by the picking period)")
table = []
for i in final:
    row = {"Strategy": all_s[i][1]}
    for label, x, y in periods:
        row[label] = round(stats(rets[i], poss[i], df.time, x, y)["Return %"], 1)
    table.append(row)
st.dataframe(pd.DataFrame(table), hide_index=True)

st.subheader("Walk-forward check")
per_year = int(n / ((df.time.iloc[-1] - df.time.iloc[0]).days / 365.25))
look, ahead = 2 * per_year, per_year // 2
wf, start = [], look
while start < n:
    end = min(start + ahead, n)
    picks = best_of(range(len(all_s)), rets, poss, df.time, start - look, start, 5)
    r = rets[picks[0]][start:end] if picks else np.zeros(end - start)
    wf.append({"From": df.time[start].date(), "Picked": all_s[picks[0]][1] if picks else "none",
               "Return %": (np.prod(1 + r) - 1) * 100,
               "Buy and hold %": (np.prod(1 + step_ret[start:end]) - 1) * 100})
    start = end
if wf:
    w = pd.DataFrame(wf)
    total = lambda col: ((1 + w[col] / 100).prod() - 1) * 100
    st.write(f"Re-picking every 6 months from the past 2 years: **{total('Return %'):.0f}%** "
             f"against **{total('Buy and hold %'):.0f}%** for holding. This tests the method of choosing, not only the winner.")
    st.dataframe(w.round(1), hide_index=True)

st.subheader("Verify it yourself")
log = trade_log(df, poss[win], ind)
st.markdown("1. Open the same stock and timeframe on a charting site and add the indicators named in the rules.\n"
            "2. Pick a trade below and find its signal candle. Check the buy rule is true there.\n"
            "3. Check the buy price equals the next candle's open.\n"
            "4. Profit % = (sell price ÷ buy price − 1) × 100.\n\n"
            "EMA, RSI and MACD can differ slightly between sites because they start from different history.")
if len(log):
    closed = log[log.Status == "Closed"]
    if len(closed):
        st.write(f"{len(closed)} closed trades, {(closed['Profit %'] > 0).mean() * 100:.0f}% profitable, "
                 f"average {closed['Profit %'].mean():.2f}% per trade.")
    st.dataframe(log, hide_index=True)
    st.download_button("Download trades (CSV)", log.to_csv(index=False), f"{symbol}_{tf}_trades.csv")
