import pandas as pd
import streamlit as st
import store

st.title("Wishlist")
repo, token = st.secrets["GITHUB_REPO"], st.secrets["GITHUB_TOKEN"]
wl, sha = store.load(repo, token)
if not wl:
    st.info("Nothing yet. Add a stock from Strategy Finder.")
    st.stop()

rows, trades, realised, open_pnl = [], [], 0, 0
for sym, w in wl.items():
    h = w["holding"]
    pnl = (w["price"] - h["price"]) * h["qty"] if h else 0
    open_pnl += pnl
    status = f"{w['pending'].title()} at next open" if w["pending"] else ("Holding" if h else "Waiting")
    rows.append({"Stock": sym, "Strategy": w["strategy"], "Added": w["added"], "Last close": w["price"],
                 "As of": w["last_date"], "Status": status, "Buy price": h["price"] if h else None,
                 "Qty": h["qty"] if h else None, "Open profit ₹": round(pnl) if h else None})
    for t in w["trades"]:
        trades.append({"Stock": sym, **t})
        realised += t["profit"]

a, b = st.columns(2)
a.metric("Closed profit", f"₹{realised:,.0f}")
b.metric("Open profit", f"₹{open_pnl:,.0f}")
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.subheader("Closed paper trades")
st.dataframe(pd.DataFrame(trades), hide_index=True)

st.subheader("Remove a stock")
sym = st.selectbox("Stock", list(wl))
pin = st.text_input("Wishlist password", type="password")
if st.button("Remove"):
    if pin != st.secrets["APP_PASSWORD"]:
        st.error("Wrong password.")
    else:
        del wl[sym]
        store.save(repo, token, wl, sha)
        st.rerun()
