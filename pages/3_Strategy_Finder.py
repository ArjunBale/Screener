"""Single-stock strategy finder. Long only, no costs."""
import numpy as np
import pandas as pd
import streamlit as st

import store
import strategy_core as core
from strategy_core import WHY, strategies, stats, best_of, trade_log

instruments = st.cache_data(ttl=86400)(core.instruments)
candles = st.cache_data(ttl=3600, show_spinner="Downloading candles...")(core.candles)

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

if tf == "Daily":
    pin = st.text_input("Wishlist password", type="password")
    if st.button("⭐ Add to wishlist"):
        if pin != st.secrets["APP_PASSWORD"]:
            st.error("Wrong password.")
        else:
            wl, sha = store.load(st.secrets["GITHUB_REPO"], st.secrets["GITHUB_TOKEN"])
            if wl.get(symbol, {}).get("holding"):
                st.warning("This stock has an open paper trade, so its strategy is locked until it sells.")
            else:
                old = wl.get(symbol, {}).get("trades", [])
                wl[symbol] = {"strategy": name, "added": str(df.time.iloc[-1].date()),
                              "last_date": str(df.time.iloc[-1].date()), "price": float(df.close.iloc[-1]),
                              "pending": None, "holding": None, "trades": old}
                store.save(st.secrets["GITHUB_REPO"], st.secrets["GITHUB_TOKEN"], wl, sha)
                st.success(f"{symbol} added with {name}.")
else:
    st.info("Switch to Daily to add this stock to your wishlist.")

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
