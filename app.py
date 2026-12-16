import pandas as pd, plotly.graph_objects as go, streamlit as st
from pathlib import Path

st.set_page_config(page_title="Trend Pullback Screener", layout="wide")

files = sorted(Path("data/results").glob("*.parquet"))
today = pd.read_parquet(files[-1])
prev = pd.read_parquet(files[-2]) if len(files) > 1 else None

passed = today[today.passed]
new = set(passed.ticker) - set(prev[prev.passed].ticker) if prev is not None else set()
dropped = set(prev[prev.passed].ticker) - set(passed.ticker) if prev is not None else set()

st.title("Trend Pullback Screener")
st.caption(f"Data as of {files[-1].stem}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Screened", len(today)); c2.metric("Passing", len(passed))
c3.metric("New today", len(new)); c4.metric("Dropped", len(dropped))

# sidebar filters
inds = st.sidebar.multiselect("Industry", sorted(today.Industry.dropna().unique()))
min_val = st.sidebar.slider("Min avg traded value (₹ cr)", 0, 50, 2)

def filt(df):
    df = df[df.avg_traded_value_cr >= min_val]
    return df[df.Industry.isin(inds)] if inds else df

tab1, tab2, tab3 = st.tabs(["Passing", "Near-miss (4/5)", "All"])
cols = ["ticker", "Company Name", "Industry", "close", "pct_above_52w_low",
        "pct_above_ema220", "days_since_dip", "avg_traded_value_cr"]

with tab1:
    st.dataframe(filt(passed)[cols].sort_values("pct_above_ema220"),
                 use_container_width=True, hide_index=True)
    if new: st.success("New: " + ", ".join(sorted(new)))
with tab2:
    near = filt(today[today.rules_passed == 4]).copy()
    rule_cols = [c for c in today.columns if c.startswith("r") and c[1].isdigit()]
    near["failed"] = near[rule_cols].apply(lambda r: ", ".join(k for k in rule_cols if not r[k]), axis=1)
    st.dataframe(near[cols + ["failed"]], use_container_width=True, hide_index=True)
with tab3:
    st.dataframe(filt(today)[cols + ["rules_passed"]], use_container_width=True, hide_index=True)

# chart
import yfinance as yf

@st.cache_data(ttl=3600)
def load_prices(ticker):
    d = yf.download(ticker, period="3y", auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d.dropna()

st.subheader("Chart")
pick = st.selectbox("Stock", sorted(today.ticker))
d = load_prices(pick)
c = d["Close"]
fig = go.Figure()
fig.add_scatter(x=d.index, y=c, name="Close")
fig.add_scatter(x=d.index, y=c.rolling(50).mean(), name="SMA 50")
fig.add_scatter(x=d.index, y=c.rolling(150).mean(), name="SMA 150")
fig.add_scatter(x=d.index, y=c.ewm(span=220, adjust=False).mean(), name="EMA 220")
fig.add_scatter(x=d.index, y=d["Low"].rolling(252).min() * 1.25, name="1.25 × 52w low",
                line=dict(dash="dot"))
fig.update_layout(height=550, hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)