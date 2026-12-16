import traceback
import pandas as pd
from pathlib import Path
from universe import load_universe
from fetch import update_prices
from engine import run_screen
from alerts import send

PRICES_FILE = Path("data/prices.parquet")
LAST_FULL = Path("data/last_full.txt")


def need_full_refresh():
    # Full re-download once a week keeps prices correct after splits/bonuses
    if not LAST_FULL.exists():
        if PRICES_FILE.exists():
            LAST_FULL.write_text(pd.Timestamp.today().strftime("%Y-%m-%d"))
            return False
        return True
    last = pd.Timestamp(LAST_FULL.read_text().strip())
    return (pd.Timestamp.today() - last).days >= 7


def fmt(df):
    rows = df.sort_values("pct_above_ema220")
    return [
        f"• {r.ticker.replace('.NS', '')}  ₹{r.close}  "
        f"({r.pct_above_ema220:+.1f}% vs EMA220, dipped {int(r.days_since_dip)}d ago)"
        for r in rows.itertuples()
    ]


def main():
    now = pd.Timestamp.now(tz="Asia/Kolkata")

    full = need_full_refresh()
    if full and PRICES_FILE.exists():
        PRICES_FILE.unlink()

    uni = load_universe()
    prices = update_prices(uni.ticker.tolist())
    if full:
        LAST_FULL.write_text(now.strftime("%Y-%m-%d"))

    # Before 4 PM the market may still be open, so ignore today's unfinished candle
    if now.hour < 16:
        prices = prices[prices["Date"].dt.date < now.date()]

    res = run_screen(prices, uni)
    if len(res) < 300:
        send(f"⚠️ Screener warning: only {len(res)} stocks screened. "
             "Part of the data download may have failed.")

    Path("data/results").mkdir(parents=True, exist_ok=True)
    day = res["date"].max().strftime("%Y-%m-%d")
    out = Path(f"data/results/{day}.parquet")
    prev_files = sorted(f for f in out.parent.glob("*.parquet") if f.stem < day)
    res.to_parquet(out)

    passed = res[res.passed]
    print(f"{day}: {len(passed)} passed of {len(res)} screened")

    if not prev_files:
        lines = [f"✅ Screener is live. {day}: {len(passed)} stocks passing now:", ""]
        lines += fmt(passed)
    else:
        prev = pd.read_parquet(prev_files[-1])
        prev_passed = set(prev[prev.passed].ticker)
        new = passed[~passed.ticker.isin(prev_passed)]
        dropped = prev_passed - set(passed.ticker)
        lines = [f"📈 Screener {day}",
                 f"Passing: {len(passed)} | New: {len(new)} | Dropped: {len(dropped)}"]
        if len(new):
            lines += ["", "NEW today:"] + fmt(new)
        if dropped:
            lines += ["", "Dropped: " + ", ".join(sorted(t.replace(".NS", "") for t in dropped))]
    send("\n".join(lines))


try:
    main()
except Exception:
    err = traceback.format_exc()
    print(err)
    send("❌ Screener failed:\n" + err[-500:])
    raise