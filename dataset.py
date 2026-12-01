import os
import pandas as pd
import yfinance as yf

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

DEFAULT_PATH = os.path.join(BASE_DIR, "data", "dataset.csv")


def download(path=DEFAULT_PATH, ticker="IEF", start="2002-08-01"):
    df = yf.download(ticker, start=start, interval="1mo", auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError(f"Nessun dato restituito per il ticker {ticker}")

    # Gestisce sia MultiIndex (comune nelle versioni recenti di yfinance) sia colonne singole
    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"].iloc[:, 0]
    else:
        close = df["Close"]

    s = close.astype(float).sort_index()
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp()
    s.index.name = "date"
    s.name = ticker

    out = s.loc[start:].dropna().to_frame()
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path)
    print(f"Salvate {len(out)} osservazioni in: {path}")
    return path


def load(path=DEFAULT_PATH):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    s = df.iloc[:, 0].astype(float)
    s.index.freq = pd.infer_freq(s.index)
    return s


if __name__ == "__main__":
    download()