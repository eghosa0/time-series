import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from presentation.scripts.tests import ACF_test, PACF_test, ljung_box_pvalues

FIG_DIR = "figures"
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def _finish(fig, name):
    fig.tight_layout()
    if name:
        os.makedirs(FIG_DIR, exist_ok=True)
        fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=150)
    plt.show()


# ----------------------------------------------------------------------
# Dati
# ----------------------------------------------------------------------
def plot_price_vs_total_return(dates, close, adj_close, name="prezzo_vs_total_return"):
    """Prezzo di chiusura e prezzo rettificato per le cedole, entrambi posti a 100 all'inizio."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(dates, 100 * close / close[0], label="Close (solo prezzo)")
    axes[0].plot(dates, 100 * adj_close / adj_close[0], label="Adj Close (rendimento totale)")
    axes[0].set_title("IEF: valore di 100 investiti ad agosto 2002")
    axes[0].legend()
    gap = 100 * (np.log(adj_close / adj_close[0]) - np.log(close / close[0]))
    axes[1].plot(dates, gap, color="tab:purple")
    axes[1].set_title("Differenza cumulata dei log-rendimenti (cedole), punti %")
    _finish(fig, name)


def plot_series(dates, price, title, name=None):
    """Come nelle slide: prezzi, log-prezzi e log-rendimenti (x100)."""
    logp = 100 * np.log(price)
    r = np.diff(logp)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(dates, price)
    axes[0].set_title(f"{title}: prezzo $P_t$")
    axes[1].plot(dates, logp, color="tab:orange")
    axes[1].set_title(r"log-prezzo $p_t = 100 \log P_t$")
    axes[2].plot(dates[1:], r, color="tab:green", linewidth=0.9)
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_title(r"log-rendimento $r_t = p_t - p_{t-1}$ (%)")
    _finish(fig, name)


def plot_rw_simulations(dates, logp, simulations, name="rw_simulati"):
    """Log-prezzo osservato contro percorsi simulati dal random walk stimato."""
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, s in enumerate(simulations):
        ax.plot(dates, s, linewidth=0.9, alpha=0.7, label="RW simulato" if i == 0 else None)
    ax.plot(dates, logp, color="black", linewidth=1.6, label="IEF osservato")
    ax.set_title("Log-prezzo osservato e percorsi simulati dal random walk con drift stimato")
    ax.legend()
    _finish(fig, name)


# ----------------------------------------------------------------------
# Distribuzione dei rendimenti
# ----------------------------------------------------------------------
def plot_distribution(r, title="Log-rendimenti mensili", name="distribuzione"):
    """Istogramma con la normale di stessa media e varianza, e Q-Q plot."""
    r = np.asarray(r, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(r, bins=30, density=True, alpha=0.6, color="tab:green", edgecolor="black", label="Empirica")
    x = np.linspace(r.min(), r.max(), 300)
    axes[0].plot(x, stats.norm.pdf(x, r.mean(), r.std()), "r--", linewidth=2, label="Normale")
    axes[0].set_title(f"{title}: istogramma")
    axes[0].legend()
    stats.probplot((r - r.mean()) / r.std(), dist="norm", plot=axes[1])
    axes[1].set_title("Q-Q plot (standardizzati)")
    _finish(fig, name)


def plot_simulated_normal(dates, r, n_sims=3, seed=0, name="rendimenti_vs_normale"):
    """Rendimenti osservati e tre serie simulate da N(media, varianza campionarie) (slide 52-53)."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True, sharey=True)
    axes = axes.ravel()
    axes[0].plot(dates, r, color="black", linewidth=0.9)
    axes[0].set_title("IEF osservato")
    for i in range(1, n_sims + 1):
        axes[i].plot(dates, rng.normal(r.mean(), r.std(), len(r)), linewidth=0.9)
        axes[i].set_title(f"Simulato N(μ, σ²) #{i}")
    _finish(fig, name)


def plot_rolling_moments(dates, r, window=36, name="momenti_mobili"):
    """Media e deviazione standard mobili: controllo grafico di stazionarieta' e varianza costante."""
    import pandas as pd

    s = pd.Series(r, index=dates)
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    axes[0].plot(s.rolling(window).mean(), color="tab:blue")
    axes[0].axhline(s.mean(), color="black", linestyle="--", linewidth=1, label="media campionaria")
    axes[0].set_title(f"Media mobile a {window} mesi")
    axes[0].legend()
    axes[1].plot(s.rolling(window).std(), color="tab:red")
    axes[1].axhline(s.std(), color="black", linestyle="--", linewidth=1, label="deviazione standard campionaria")
    axes[1].set_title(f"Deviazione standard mobile a {window} mesi")
    axes[1].legend()
    _finish(fig, name)


# ----------------------------------------------------------------------
# Correlazione seriale
# ----------------------------------------------------------------------
def _stem(ax, values, title):
    lags = np.arange(1, len(values))
    ax.stem(lags, values[1:], basefmt=" ")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("ritardo")


def plot_acf_pacf(series, nlags=24, title="", name=None):
    """ACF con bande di Bartlett e PACF con banda 1.96/sqrt(T)."""
    acf, pacf = ACF_test(series, nlags), PACF_test(series, nlags)
    acf.test()
    pacf.test()
    lags = np.arange(1, acf.nlags + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    _stem(axes[0], acf.values, f"ACF {title}")
    axes[0].fill_between(lags, -acf.bounds[1:], acf.bounds[1:], color="tab:blue", alpha=0.15, label="Bartlett 95%")
    axes[0].legend(loc="upper right")
    _stem(axes[1], pacf.values, f"PACF {title}")
    axes[1].fill_between(np.arange(1, pacf.nlags + 1), -pacf.bound, pacf.bound, color="tab:blue", alpha=0.15,
                         label="±1.96/√T")
    axes[1].legend(loc="upper right")
    for ax in axes:
        ax.set_ylim(-1.05 if min(acf.values.min(), pacf.values.min()) < -0.3 else -0.35, 1.05)
    _finish(fig, name)


def plot_ljung_box(series_dict, max_lag=24, n_params=0, name=None):
    """p-value del Ljung-Box per m = 1..max_lag, per una o piu' serie."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for label, x in series_dict.items():
        ax.plot(np.arange(1, max_lag + 1), ljung_box_pvalues(x, max_lag, n_params), marker="o", markersize=3, label=label)
    ax.axhline(0.05, color="red", linestyle="--", linewidth=1, label="5%")
    ax.set_ylim(0, 1)
    ax.set_xlabel("m (numero di autocorrelazioni nel test)")
    ax.set_ylabel("p-value")
    ax.set_title("Test di Ljung-Box: p-value al variare di m")
    ax.legend()
    _finish(fig, name)


# ----------------------------------------------------------------------
# Identificazione e diagnostica
# ----------------------------------------------------------------------
def plot_ic_heatmap(ic_table, criteria=("AIC", "BIC", "HQ"), name="criteri_informativi"):
    """Criteri informativi per ogni coppia (p, q): il minimo e' segnato con un riquadro."""
    pmax, qmax = int(ic_table["p"].max()), int(ic_table["q"].max())
    fig, axes = plt.subplots(1, len(criteria), figsize=(4.3 * len(criteria), 3.8))
    for ax, c in zip(np.atleast_1d(axes), criteria):
        grid = np.full((pmax + 1, qmax + 1), np.nan)
        for _, row in ic_table.iterrows():
            grid[int(row["p"]), int(row["q"])] = row[c]
        im = ax.imshow(grid, cmap="viridis_r", origin="lower")
        i, j = np.unravel_index(np.nanargmin(grid), grid.shape)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2.5))
        for a in range(pmax + 1):
            for b in range(qmax + 1):
                ax.text(b, a, f"{grid[a, b]:.3f}", ha="center", va="center", fontsize=7, color="white")
        ax.set_xticks(range(qmax + 1))
        ax.set_yticks(range(pmax + 1))
        ax.set_xlabel("q")
        ax.set_ylabel("p")
        ax.set_title(c)
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8)
    _finish(fig, name)


def plot_residual_diagnostics(dates, model, title, nlags=24, name=None):
    """Residui nel tempo, istogramma, Q-Q plot e ACF dei residui con bande di Bartlett.
    dates: date della serie usata per stimare il modello (i residui partono da model.start)."""
    e = np.asarray(model.residuals, dtype=float)
    d = dates[len(dates) - len(e):]
    acf = ACF_test(e, nlags)
    acf.test()
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    axes[0, 0].plot(d, e, color="tab:orange", linewidth=0.9)
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set_title(f"Residui: {title}")
    axes[0, 1].hist(e, bins=30, density=True, alpha=0.6, color="tab:orange", edgecolor="black")
    x = np.linspace(e.min(), e.max(), 300)
    axes[0, 1].plot(x, stats.norm.pdf(x, e.mean(), e.std()), "r--", linewidth=2)
    axes[0, 1].set_title("Istogramma e normale")
    stats.probplot((e - e.mean()) / e.std(), dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q plot")
    _stem(axes[1, 1], acf.values, "ACF dei residui")
    lags = np.arange(1, acf.nlags + 1)
    axes[1, 1].fill_between(lags, -acf.bounds[1:], acf.bounds[1:], color="tab:blue", alpha=0.15)
    axes[1, 1].set_ylim(-0.35, 0.35)
    _finish(fig, name)


# ----------------------------------------------------------------------
# Previsione
# ----------------------------------------------------------------------
def plot_static_forecasts(dates, forecasts, show_interval="Random walk + drift", name="previsioni_statiche"):
    """Previsioni a un passo fuori campione dei rendimenti, con l'intervallo al 95% di un modello."""
    first = next(iter(forecasts.values()))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(dates, first["actual"], color="black", linewidth=1.2, label="Osservato")
    f = forecasts[show_interval]
    ax.fill_between(dates, f["lower"], f["upper"], color="grey", alpha=0.2, label=f"Intervallo 95% ({show_interval})")
    for label, f in forecasts.items():
        ax.plot(dates, f["pred"], linewidth=1.2, label=label)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title("Previsioni statiche a un passo dei log-rendimenti (%)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    _finish(fig, name)


def plot_cumulative_loss(dates, forecasts, benchmark="Random walk + drift", name="perdita_cumulata"):
    """Somma cumulata di e_A^2 - e_bench^2: sotto zero il modello A sta prevedendo meglio del benchmark."""
    eb = forecasts[benchmark]["error"]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    for label, f in forecasts.items():
        if label != benchmark:
            ax.plot(dates, np.cumsum(f["error"] ** 2 - eb**2), label=label)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"Differenza cumulata degli errori quadratici rispetto a '{benchmark}'")
    ax.legend(fontsize=8)
    _finish(fig, name)


def plot_dynamic_vs_static(dates, actual, dynamic, static, name="dinamica_vs_statica"):
    """Come nelle slide: previsione dinamica (origine fissa) contro statica (aggiornata ogni mese)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, f, title in [(axes[0], dynamic, "Previsione dinamica"), (axes[1], static, "Previsione statica")]:
        ax.plot(dates, actual, color="black", label="Osservato")
        ax.plot(dates, f["pred"], "b--", label="Previsione")
        ax.plot(dates, f["lower"], "r--", linewidth=0.9, label="Intervallo 95%")
        ax.plot(dates, f["upper"], "r--", linewidth=0.9)
        ax.set_title(title)
        ax.legend(fontsize=8)
    _finish(fig, name)


def plot_price_forecast(dates, price, fc_table, history=60, name="previsione_prezzo"):
    """Previsione del prezzo con intervallo al 95% (fc_table da analysis.price_forecast_table)."""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dates[-history:], price[-history:], color="black", label="Osservato")
    ax.plot(fc_table.index, fc_table["previsione"], color="tab:red", label="Previsione (mediana)")
    ax.fill_between(fc_table.index, fc_table["inf. 95%"], fc_table["sup. 95%"], color="tab:red", alpha=0.2,
                    label="Intervallo 95%")
    ax.set_title("Previsione a 12 mesi del prezzo rettificato di IEF")
    ax.legend(loc="upper left")
    _finish(fig, name)


# ----------------------------------------------------------------------
# Strategie e Monte Carlo
# ----------------------------------------------------------------------
def plot_equity_curves(dates, r, positions, cost=0.05, name="strategie"):
    """Valore di 100 investiti con ogni strategia e mesi in cui ciascuna e' investita."""
    from presentation.scripts.strategy import backtest, wealth

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for label, pos in positions.items():
        axes[0].plot(dates, wealth(backtest(r, pos, cost)), linewidth=1.4, label=label)
    axes[0].set_title("Valore di 100 investiti all'inizio del periodo di prova")
    axes[0].legend()
    for k, (label, pos) in enumerate(positions.items()):
        axes[1].fill_between(dates, k, k + 0.8 * np.asarray(pos), step="post", alpha=0.7)
    axes[1].set_yticks(np.arange(len(positions)) + 0.4)
    axes[1].set_yticklabels(list(positions))
    axes[1].set_title("Mesi investiti (pieno) e in liquidità (vuoto)")
    axes[1].grid(False)
    _finish(fig, name)


def plot_mc_sharpe(mc, observed, benchmark="Buy & hold", name="montecarlo_sharpe"):
    """Distribuzione Monte Carlo sotto H0 del vantaggio sullo Sharpe del buy & hold, con il valore osservato."""
    others = [c for c in mc.columns if c != benchmark]
    fig, axes = plt.subplots(1, len(others), figsize=(6.2 * len(others), 3.8))
    for ax, name_s in zip(np.atleast_1d(axes), others):
        d = mc[name_s] - mc[benchmark]
        obs = observed[name_s] - observed[benchmark]
        p = (1 + (d >= obs).sum()) / (len(d) + 1)
        ax.hist(d, bins=60, color="tab:blue", alpha=0.6, edgecolor="white")
        ax.axvline(d.quantile(0.95), color="black", linestyle="--", linewidth=1, label="95° percentile sotto H0")
        ax.axvline(obs, color="tab:red", linewidth=2, label=f"osservato = {obs:+.3f}")
        ax.set_title(f"{name_s}: Sharpe − Sharpe B&H, p = {p:.2f}")
        ax.legend(fontsize=8)
    _finish(fig, name)


def plot_coverage_mc(cov, observed, name="montecarlo_copertura"):
    """Copertura degli intervalli al 95% nelle storie simulate dal modello, con quella osservata."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    vals, counts = np.unique(np.round(100 * cov, 1), return_counts=True)
    ax.bar(vals, counts / counts.sum(), width=1.2, color="tab:blue", alpha=0.6)
    ax.axvline(100 * observed, color="tab:red", linewidth=2, label=f"osservata = {100 * observed:.1f}%")
    ax.set_xlabel("copertura degli intervalli al 95% (%)")
    ax.set_title("Copertura su 58 mesi se il modello fosse quello vero")
    ax.legend()
    _finish(fig, name)


def plot_price_paths(dates, price, paths, fc_table, history=60, n_show=60, name="montecarlo_prezzo"):
    """Percorsi simulati del prezzo, quantili Monte Carlo e intervallo analitico al 95%."""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dates[-history:], price[-history:], color="black", label="Osservato")
    fut = fc_table.index
    for k in range(min(n_show, len(paths))):
        ax.plot(fut, paths[k], color="tab:blue", linewidth=0.5, alpha=0.25)
    q = np.quantile(paths, [0.025, 0.5, 0.975], axis=0)
    ax.plot(fut, q[1], color="tab:blue", linewidth=2, label="Mediana Monte Carlo")
    ax.plot(fut, q[0], color="tab:blue", linestyle=":", linewidth=2, label="Quantili MC 2,5% e 97,5%")
    ax.plot(fut, q[2], color="tab:blue", linestyle=":", linewidth=2)
    ax.plot(fut, fc_table["inf. 95%"], color="tab:red", linestyle="--", linewidth=1, label="Intervallo analitico 95%")
    ax.plot(fut, fc_table["sup. 95%"], color="tab:red", linestyle="--", linewidth=1)
    ax.set_title(f"{len(paths)} percorsi simulati del prezzo a 12 mesi (ne sono disegnati {min(n_show, len(paths))})")
    ax.legend(loc="upper left", fontsize=8)
    _finish(fig, name)
