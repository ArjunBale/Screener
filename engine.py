import pandas as pd

MIN_DAYS = 300

def evaluate(d, dip_days=63, low_mult=1.25):
    c, low = d["Close"], d["Low"]
    if len(d) < MIN_DAYS:
        return None

    sma50 = c.rolling(50).mean()
    sma150 = c.rolling(150).mean()
    ema220 = c.ewm(span=220, adjust=False).mean()
    low52 = low.rolling(252).min()

    below = (c < ema220)
    dipped = below.iloc[-dip_days:].any()

    r = {
        "r1_sma150_gt_ema220": sma150.iloc[-1] > ema220.iloc[-1],
        "r2_close_gt_sma50": c.iloc[-1] > sma50.iloc[-1],
        "r3_sma50_gt_sma150": sma50.iloc[-1] > sma150.iloc[-1],
        "r4_above_52w_low": c.iloc[-1] > low_mult * low52.iloc[-1],
        "r5_dipped_below_ema220": bool(dipped),
    }
    r["rules_passed"] = sum(r.values())
    r["passed"] = r["rules_passed"] == 5

    last_dip = below.iloc[-dip_days:]
    r.update({
        "close": round(c.iloc[-1], 2),
        "pct_above_52w_low": round((c.iloc[-1] / low52.iloc[-1] - 1) * 100, 1),
        "pct_above_ema220": round((c.iloc[-1] / ema220.iloc[-1] - 1) * 100, 1),
        "days_since_dip": int(len(last_dip) - 1 - last_dip.values.nonzero()[0][-1]) if dipped else None,
        "avg_traded_value_cr": round((c * d["Volume"]).iloc[-20:].mean() / 1e7, 1),
        "date": d["Date"].iloc[-1],
    })
    return r

def run_screen(prices, universe, min_value_cr=2.0, **kw):
    rows = []
    for t, d in prices.groupby("ticker"):
        res = evaluate(d.reset_index(drop=True), **kw)
        if res:
            res["ticker"] = t
            rows.append(res)
    out = pd.DataFrame(rows).merge(universe, on="ticker", how="left")
    return out[out["avg_traded_value_cr"] >= min_value_cr]