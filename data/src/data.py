from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

# --- Répertoires ---
DATA_DIR = Path("data")
(DATA_DIR / "raw").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "processed").mkdir(parents=True, exist_ok=True)

# --- Univers ---
stocks = ["AAPL","MSFT","AMZN","GOOGL","NVDA","META","NFLX","AMD","TSLA","QCOM"]
crypto = ["BTC-USD","ETH-USD"]
mix = ["SPY","BTC-USD"]  # 50/50
tickers = sorted(set(stocks + crypto + mix))

START = "2017-01-01"

# --- Téléchargement prix ajustés ---
# auto_adjust=True → les 'Close' sont ajustés splits/dividendes
prices = yf.download(tickers, start=START, auto_adjust=True, progress=False)["Close"]
prices = prices.sort_index().ffill()

# Sauvegarde brute
prices.to_csv(DATA_DIR / "raw" / "prices_close.csv")

# --- Rendements log ---
rets = np.log(prices / prices.shift(1))

# Portefeuille A : Actions (EW)
r_stocks = rets[stocks].dropna(how="any")
port_A = r_stocks.mean(axis=1).to_frame("P_A")

# Portefeuille B : Crypto (EW)
r_crypto = rets[crypto].dropna(how="any")
port_B = r_crypto.mean(axis=1).to_frame("P_B")

# Portefeuille C : Mixte (50% SPY, 50% BTC)
r_mix = rets[["SPY","BTC-USD"]].dropna(how="any")
port_C = (0.5*r_mix["SPY"] + 0.5*r_mix["BTC-USD"]).to_frame("P_C")

# Sauvegardes
r_stocks.to_csv(DATA_DIR / "processed" / "returns_stocks.csv")
r_crypto.to_csv(DATA_DIR / "processed" / "returns_crypto.csv")
r_mix.to_csv(DATA_DIR / "processed" / "returns_mix.csv")
pd.concat([port_A, port_B, port_C], axis=1).to_csv(DATA_DIR / "processed" / "returns_portfolios.csv")

# Petites vérifs de sanity check
def summary(df, name):
    print(f"\n== {name} ==")
    print(f"Dates: {df.index.min().date()} → {df.index.max().date()}  |  N={len(df):,}")
    print(df.describe(percentiles=[0.01,0.05,0.5]).T[["mean","std","1%","5%"]].round(4))

summary(r_stocks, "Rendements Actions (individuels)")
summary(r_crypto, "Rendements Crypto (individuels)")
summary(r_mix, "Rendements Mix (individuels)")
summary(pd.concat([port_A,port_B,port_C], axis=1), "Rendements Portefeuilles (P_A, P_B, P_C)")