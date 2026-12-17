"""Daily run: fill pending paper orders at the open, then check today's close for new signals."""
import os
import requests
import store
from strategy_core import candles, instruments, strategies

CAPITAL = 50000

def main():
    repo, gh = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    wl, sha = store.load(repo, gh)
    keys, msgs, failed = instruments(), [], []
    for sym, w in wl.items():
        try:
            df = candles(keys[sym], "Daily")
            signal = next(s[4] for s in strategies(df) if s[1] == w["strategy"])
            for i in range(1, len(df)):
                day = str(df.time[i].date())
                if day <= w["last_date"]:
                    continue
                price = float(df.open[i])
                if w["pending"] == "buy":
                    qty = int(CAPITAL // price)
                    if qty:
                        w["holding"] = {"date": day, "price": price, "qty": qty}
                        msgs.append(f"PAPER BUY {sym}: {qty} shares at ₹{price:.2f} on {day}")
                    else:
                        msgs.append(f"{sym}: one share costs more than ₹{CAPITAL}, not bought")
                elif w["pending"] == "sell":
                    h = w["holding"]
                    pnl = (price - h["price"]) * h["qty"]
                    w["trades"].append({"bought": h["date"], "buy": h["price"], "sold": day,
                                        "sell": price, "qty": h["qty"], "profit": round(pnl, 2)})
                    w["holding"] = None
                    msgs.append(f"PAPER SELL {sym} at ₹{price:.2f} on {day}. Profit/loss: ₹{pnl:.0f}")
                w["pending"] = None
                if w["holding"] and signal[i] == 0:
                    w["pending"] = "sell"
                elif not w["holding"] and signal[i] == 1 and signal[i - 1] == 0:
                    w["pending"] = "buy"
                if w["pending"]:
                    msgs.append(f"{w['pending'].upper()} SIGNAL {sym} ({w['strategy']}) at close ₹{df.close[i]:.2f} "
                                f"on {day}. Paper trade fills at the next open.")
                w["last_date"], w["price"] = day, float(df.close[i])
        except Exception as e:
            failed.append(f"{sym}: {e}")
    store.save(repo, gh, wl, sha)
    bot, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":  # manual run
        msgs.append(f"Test OK: tracker ran, {len(wl)} wishlisted stocks checked")
    for text in msgs + [f"Tracker problem - {f}" for f in failed]:
        requests.post(f"https://api.telegram.org/bot{bot}/sendMessage",
                      data={"chat_id": chat, "text": text}, timeout=30).raise_for_status()
    print(f"{len(wl)} stocks checked, {len(msgs)} alerts, {len(failed)} problems")

if __name__ == "__main__":
    main()
