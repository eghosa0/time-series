import os

import pandas as pd

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

DEFAULT_PATH = os.path.join(BASE_DIR, "data", "dataset.csv")


def download(path=DEFAULT_PATH, ticker="IEF", start="2002-08-01"):
    """Scarica da Yahoo Finance i prezzi mensili dell'ETF e salva close e adj_close.

    - close: prezzo di chiusura dell'ultimo giorno del mese (solo prezzo).
    - adj_close: prezzo rettificato per le cedole distribuite (indice di rendimento totale).
    Il primo mese (luglio 2002, quotazione dal 26/07) e il mese in corso sono incompleti
    e vengono esclusi.
    """
    import yfinance as yf

    df = yf.download(ticker, start=start, interval="1mo", auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError(f"Nessun dato restituito per il ticker {ticker}")

    def col(name):
        c = df[name]
        return c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c

    out = pd.DataFrame({"close": col("Close"), "adj_close": col("Adj Close")}).astype(float)
    out.index = pd.to_datetime(out.index).to_period("M").to_timestamp()
    out.index.name = "date"

    current_month = pd.Timestamp.today().to_period("M").to_timestamp()
    out = out.loc[start:].loc[lambda d: d.index < current_month].dropna()

    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path)
    print(f"Salvate {len(out)} osservazioni mensili complete in: {path}")
    return path


def load(path=DEFAULT_PATH):
    """DataFrame con le colonne close e adj_close, indice mensile."""
    df = pd.read_csv(path, index_col=0, parse_dates=True).astype(float)
    df.index.freq = pd.infer_freq(df.index)
    return df


if __name__ == "__main__":
    download()
