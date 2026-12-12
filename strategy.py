"""Strategie costruite sui modelli del progetto e loro validazione Monte Carlo.

Convenzioni
- r: log-rendimenti mensili in punti percentuali (r_t = p_t - p_{t-1}, p = 100 log P).
- La posizione per il mese t vale 1 (investiti in IEF) o 0 (liquidita' a rendimento nullo) ed e'
  decisa solo con le informazioni disponibili alla fine del mese t-1.
- Le funzioni *_paths lavorano su una matrice R (percorsi x mesi): ogni riga e' una storia simulata.
"""
import numpy as np
import pandas as pd

from presentation.scripts.models import static_forecasts


# ----------------------------------------------------------------------
# Segnali sui dati osservati
# ----------------------------------------------------------------------
def model_signal(build_model, r, n_eval):
    """Investiti nel mese t se la previsione statica del modello per r_t e' positiva.
    Usa static_forecasts: il modello e' ristimato ogni mese sui dati fino a t-1 (finestra crescente)."""
    return (static_forecasts(build_model, r, n_eval)["pred"] > 0).astype(float)


def sma_signal(price, n_eval, window=12):
    """Trend sul prezzo: investiti nel mese t se P_{t-1} supera la sua media mobile a `window` mesi."""
    price = np.asarray(price, dtype=float)
    return sma_signal_paths(np.diff(100 * np.log(price))[None, :], n_eval, window)[0]


# ----------------------------------------------------------------------
# Backtest e misure di performance
# ----------------------------------------------------------------------
def backtest(r, position, cost=0.05):
    """Log-rendimenti mensili (%) della strategia: posizione * rendimento meno `cost` punti % per ogni
    cambio di posizione (il primo ingresso nel mercato conta come operazione)."""
    r, position = np.asarray(r, dtype=float), np.asarray(position, dtype=float)
    trades = np.abs(np.diff(position, prepend=0.0, axis=-1))
    return position * r - cost * trades


def sharpe(ret):
    """Indice di Sharpe annualizzato con liquidita' a rendimento nullo: sqrt(12) * media / dev. standard."""
    return np.sqrt(12) * ret.mean(axis=-1) / ret.std(axis=-1, ddof=1)


def wealth(ret, start=100.0):
    """Valore di `start` investito all'inizio del periodo."""
    return start * np.exp(np.cumsum(ret, axis=-1) / 100)


def performance_table(r, positions, cost=0.05):
    """Rendimento e rischio di ogni strategia sullo stesso periodo."""
    rows = {}
    for name, pos in positions.items():
        ret = backtest(r, pos, cost)
        w = wealth(ret)
        peak = np.maximum.accumulate(np.concatenate([[100.0], w]))[1:]
        rows[name] = {
            "rendimento annuo %": 100 * (np.exp(12 * ret.mean() / 100) - 1),
            "volatilità annua %": np.sqrt(12) * ret.std(ddof=1),
            "Sharpe": sharpe(ret),
            "max drawdown %": 100 * (w / peak - 1).min(),
            "mesi investiti %": 100 * np.mean(pos),
            "operazioni": int(np.abs(np.diff(pos, prepend=0.0)).sum()),
            "valore finale di 100": w[-1],
        }
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------
# Simulazione Monte Carlo
# ----------------------------------------------------------------------
def simulate_arma(c, phi, theta, sigma, n_paths, T, seed=0, burn=100):
    """n_paths percorsi di lunghezza T da un ARMA con shock N(0, sigma^2); ciclo sul tempo,
    vettoriale sui percorsi. I primi `burn` valori sono scartati."""
    rng = np.random.default_rng(seed)
    phi, theta = np.atleast_1d(np.asarray(phi, dtype=float)), np.atleast_1d(np.asarray(theta, dtype=float))
    n = T + burn
    e = rng.normal(0.0, sigma, size=(n_paths, n))
    y = np.zeros((n_paths, n))
    for t in range(n):
        y[:, t] = c + e[:, t]
        for i, a in enumerate(phi, start=1):
            if t >= i:
                y[:, t] += a * y[:, t - i]
        for j, b in enumerate(theta, start=1):
            if t >= j:
                y[:, t] += b * e[:, t - j]
    return y[:, burn:]


def simulate_model(model, n_paths, T, seed=0):
    """Storie simulate dal modello ARMA stimato (stessi c, phi, theta e sigma^2)."""
    return simulate_arma(model.c, model.phi, model.theta, np.sqrt(model.sigma2), n_paths, T, seed)


def bootstrap_paths(r, n_paths, seed=0):
    """Storie ottenute estraendo con reinserimento i rendimenti osservati (rendimenti i.i.d., caso 1)."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.asarray(r, dtype=float), size=(n_paths, len(r)), replace=True)


def ar1_signal_paths(R, n_eval):
    """Segno della previsione AR(1) a un passo, stimata con OLS su finestra crescente, per ogni riga di R.
    Coincide con model_signal(lambda: ARMA(1, 0), r, n_eval): per l'AR(1) la stima condizionata e' l'OLS."""
    x, y = R[:, :-1], R[:, 1:]                       # coppie (r_{s-1}, r_s)
    n = np.arange(1, x.shape[1] + 1)
    sx, sy = np.cumsum(x, axis=1), np.cumsum(y, axis=1)
    sxx, sxy = np.cumsum(x * x, axis=1), np.cumsum(x * y, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (n * sxy - sx * sy) / (n * sxx - sx**2)
    c = (sy - phi * sx) / n
    pred = c + phi * y                               # colonna k: previsione di r_{k+2}
    T = R.shape[1]
    return (pred[:, T - n_eval - 2:T - 2] > 0).astype(float)


def sma_signal_paths(R, n_eval, window=12):
    """Segnale prezzo > media mobile a `window` mesi per ogni riga di R (il livello iniziale non conta)."""
    N, T = R.shape
    logp = np.concatenate([np.zeros((N, 1)), np.cumsum(R, axis=1)], axis=1)
    price = np.exp(logp / 100)
    csum = np.concatenate([np.zeros((N, 1)), np.cumsum(price, axis=1)], axis=1)
    sma = (csum[:, window:] - csum[:, :-window]) / window      # media dei prezzi t-window+1..t
    above = price[:, window - 1:] > sma                        # colonna j: prezzo di indice j + window - 1
    start = T - n_eval - (window - 1)
    return above[:, start:start + n_eval].astype(float)


def strategy_positions(R, n_eval, window=12):
    """Le tre strategie applicate alle storie di R: stesse regole usate sui dati osservati."""
    shape = (R.shape[0], n_eval)
    return {"Buy & hold": np.ones(shape),
            "AR(1) timing": ar1_signal_paths(R, n_eval),
            f"Trend SMA({window})": sma_signal_paths(R, n_eval, window)}


def monte_carlo(R, n_eval, cost=0.05, window=12):
    """Sharpe annuo di ogni strategia su ogni storia simulata (una riga per storia)."""
    r_eval = R[:, -n_eval:]
    return pd.DataFrame({name: sharpe(backtest(r_eval, pos, cost))
                         for name, pos in strategy_positions(R, n_eval, window).items()})


def mc_table(mc, observed, benchmark="Buy & hold"):
    """Confronto tra il vantaggio osservato sullo Sharpe del buy & hold e la sua distribuzione Monte Carlo.
    p-value = quota di storie simulate con un vantaggio almeno pari a quello osservato."""
    rows = {}
    for name in mc.columns.drop(benchmark):
        d = mc[name] - mc[benchmark]
        obs = observed[name] - observed[benchmark]
        rows[name] = {"ΔSharpe osservato": obs,
                      "ΔSharpe medio MC": d.mean(),
                      "95° percentile MC": d.quantile(0.95),
                      "storie in cui batte B&H %": 100 * (d > 0).mean(),
                      "p-value MC": (1 + (d >= obs).sum()) / (len(d) + 1)}
    return pd.DataFrame(rows).T


def power_table(r, n_eval, mc0, phis=(0.1, 0.2, 0.3), n_paths=10_000, seed=3, cost=0.05):
    """Potenza del controllo: storie generate da un AR(1) con autocorrelazione phi e stessa media e varianza
    dei dati. Quota di storie in cui il vantaggio dell'AR(1) timing supera il 95° percentile ottenuto
    sotto H0 (mc0), cioe' in cui il controllo Monte Carlo rifiuterebbe l'efficienza al 5%."""
    r = np.asarray(r, dtype=float)
    mu, s = r.mean(), r.std(ddof=1)
    crit = (mc0["AR(1) timing"] - mc0["Buy & hold"]).quantile(0.95)
    rows = {}
    for phi in phis:
        R1 = simulate_arma(mu * (1 - phi), [phi], [], s * np.sqrt(1 - phi**2), n_paths, len(r), seed)
        mc1 = monte_carlo(R1, n_eval, cost)
        d1 = mc1["AR(1) timing"] - mc1["Buy & hold"]
        rows[phi] = {"ΔSharpe medio": d1.mean(), "potenza %": 100 * (d1 > crit).mean()}
    return pd.DataFrame(rows).T.rename_axis("phi")


def coverage_paths(R, n_eval, z=1.96):
    """Copertura degli intervalli al 95% delle previsioni statiche del modello ARMA(0,0)
    (media e varianza stimate su finestra crescente) sugli ultimi n_eval mesi di ogni storia."""
    N, T = R.shape
    n = np.arange(1, T + 1)
    s1, s2 = np.cumsum(R, axis=1), np.cumsum(R**2, axis=1)
    mean = s1 / n
    var = (s2 - n * mean**2) / (n - 1)
    cols = np.arange(T - n_eval - 1, T - 1)                 # stime con dati fino a t-1
    m, sd = mean[:, cols], np.sqrt(var[:, cols])
    actual = R[:, T - n_eval:]
    return (np.abs(actual - m) <= z * sd).mean(axis=1)


def price_paths(model, last_price, h, n_paths, seed=0):
    """Prezzi simulati per i prossimi h mesi a partire dall'ultimo prezzo (rendimenti dal modello)."""
    R = simulate_model(model, n_paths, h, seed)
    return last_price * np.exp(np.cumsum(R, axis=1) / 100)


def price_mc_table(paths, fc_table, last_price):
    """Quantili Monte Carlo del prezzo a confronto con la previsione analitica (price_forecast_table)."""
    q = np.quantile(paths, [0.025, 0.5, 0.975], axis=0).T
    out = pd.DataFrame({"MC inf. 2,5%": q[:, 0], "MC mediana": q[:, 1], "MC sup. 97,5%": q[:, 2],
                        "MC P(perdita) %": 100 * (paths < last_price).mean(axis=0)}, index=fc_table.index)
    return pd.concat([fc_table[["inf. 95%", "previsione", "sup. 95%"]], out], axis=1)
