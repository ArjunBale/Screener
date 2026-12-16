import pandas as pd

def load_universe():
    df = pd.read_csv("data/nifty500.csv")
    df["ticker"] = df["Symbol"].str.strip() + ".NS"
    return df[["ticker", "Company Name", "Industry"]]