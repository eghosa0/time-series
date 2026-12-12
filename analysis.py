"""Tabelle riassuntive usate nel notebook: ogni funzione restituisce un DataFrame."""
import numpy as np
import pandas as pd
from scipy import stats

from presentation.scripts.metrics import annualize, coverage, mae, rmse
from presentation.scripts.models import ARMA
from presentation.scripts.tests import (ADF_test, DieboldMariano_test, JarqueBera_test, KPSS_test, LjungBox_test,
                   Moments_test, Stability_test, T_test)


def descriptive_table(series_dict):
    """Statistiche descrittive (come nelle slide) piu' media e volatilita' annualizzate."""
    rows = {}
    for name, x in series_dict.items():
        x = np.asarray(x, dtype=float)
        d = pd.Series(x).describe()
        mean_a, sd_a = annualize(x.mean(), x.std(ddof=1))
        d["skewness"] = stats.skew(x)
        d["excess kurtosis"] = stats.kurtosis(x)
        d["media annua (12μ)"] = mean_a
        d["volatilità annua (√12σ)"] = sd_a
        rows[name] = d
    return pd.DataFrame(rows)


def normality_table(series_dict):
    """Test su asimmetria, curtosi e Jarque-Bera."""
    rows = []
    for name, x in series_dict.items():
        m = Moments_test(x).test()
        jb, p_jb, ok, _ = JarqueBera_test(x).test()
        rows.append([name, m["skewness"], m["z_skew"], m["p_skew"], m["kurtosis"], m["z_kurt"], m["p_kurt"], jb, p_jb,
                     "non rifiutata" if ok else "rifiutata"])
    return pd.DataFrame(rows, columns=["serie", "Sk", "z(Sk)", "p(Sk)", "K", "z(K-3)", "p(K)", "JB", "p(JB)",
                                       "normalità (5%)"]).set_index("serie")


def adf_regression_table(series, regression, max_lag=12):
    """Coefficienti della regressione ADF con q scelto dalla procedura delle slide."""
    adf = ADF_test(series, regression=regression, max_lag=max_lag, lag_selection="t-stat")
    adf.test()
    f = adf.fit
    return pd.DataFrame({"coef": f["coef"], "SE": f["se"], "t": f["t"]}, index=f["names"]), adf


def unit_root_table(entries):
    """entries: lista di (nome, serie, versione). ADF (q dalle slide) e KPSS con la stessa versione."""
    rows = []
    for name, x, reg in entries:
        adf = ADF_test(x, regression=reg, max_lag=12, lag_selection="t-stat")
        a_stat, a_ok, _ = adf.test()
        kp = KPSS_test(x, regression="c" if reg == "n" else reg)
        k_stat, k_ok, _ = kp.test()
        rows.append([name, reg, adf.lag, a_stat, adf.crit, "stazionaria" if a_ok else "radice unitaria",
                     k_stat, kp.crit, "stazionaria" if k_ok else "non stazionaria"])
    return pd.DataFrame(rows, columns=["serie", "versione", "q", "ADF τ", "crit. 5%", "ADF",
                                       "KPSS η", "crit. 5%", "KPSS"])


def ljung_box_table(series_dict, lags=(6, 12, 24), n_params=0):
    rows = []
    for name, x in series_dict.items():
        for m in lags:
            q, p, ok = LjungBox_test(x, m, m - n_params).test()
            rows.append([name, m, m - n_params, q, stats.chi2.ppf(0.95, m - n_params), p,
                         "non rifiutata" if ok else "rifiutata"])
    return pd.DataFrame(rows, columns=["serie", "m", "g.d.l.", "Q", "crit. 5%", "p-value", "H0 (5%)"])


def ic_table(x, pmax=3, qmax=3, const=True):
    """Tutti gli ARMA(p, q) con p <= pmax, q <= qmax, stimati sulle stesse osservazioni."""
    start = max(pmax, qmax)
    rows = []
    for p in range(pmax + 1):
        for q in range(qmax + 1):
            m = ARMA(p, q, const=const)
            m.train(x, start=start)
            ic = m.information_criteria()
            _, pv, _ = T_test(m).test()
            slopes = [pv[i] for i, n in enumerate(m.names) if n != "const"]
            rows.append([p, q, len(m.names) + 1, ic["AIC"], ic["BIC"], ic["HQ"], m.is_stationary(), m.is_invertible(),
                         bool(np.all(np.array(slopes) < 0.05)) if slopes else np.nan])
    return pd.DataFrame(rows, columns=["p", "q", "k", "AIC", "BIC", "HQ", "stazionario", "invertibile",
                                       "AR/MA tutti signif."])


def estimates_table(model):
    z, p, _ = T_test(model).test()
    se = model.get_stats()["std_errors"]
    return pd.DataFrame({"coef": model.beta, "SE": se, "z": z, "p-value": p}, index=model.names)


def compare_models(models):
    """Coefficienti (p-value tra parentesi), radici e criteri informativi di piu' modelli (slide 163-165)."""
    cols = {}
    for name, m in models.items():
        z, p, _ = T_test(m).test()
        col = {n: f"{b:.4f} ({pv:.3f})" for n, b, pv in zip(m.names, m.beta, p)}
        ar, ma = m.roots()
        col["min |radice AR|"] = f"{np.abs(ar).min():.2f}" if len(ar) else "-"
        col["min |radice MA|"] = f"{np.abs(ma).min():.2f}" if len(ma) else "-"
        col["σ²"] = f"{m.sigma2:.4f}"
        for k, v in m.information_criteria().items():
            col[k] = f"{v:.4f}"
        cols[name] = col
    order = ["const", "ar1", "ar2", "ma1", "ma2"]
    df = pd.DataFrame(cols)
    idx = [i for i in order if i in df.index] + [i for i in df.index if i not in order]
    return df.loc[idx].fillna("")


def forecast_evaluation(forecasts, benchmark):
    """RMSE, MAE, copertura e Diebold-Mariano (MSE e MAE) rispetto al benchmark."""
    eb = forecasts[benchmark]["error"]
    rows = []
    for name, f in forecasts.items():
        e = f["error"]
        row = [name, rmse(e), mae(e), coverage(f["actual"], f["lower"], f["upper"]), rmse(e) / rmse(eb)]
        if name == benchmark:
            row += [np.nan] * 4
        else:
            dm_mse, p_mse, _ = DieboldMariano_test(e, eb, "mse").test()
            dm_mae, p_mae, _ = DieboldMariano_test(e, eb, "mae").test()
            row += [dm_mse, p_mse, dm_mae, p_mae]
        rows.append(row)
    return pd.DataFrame(rows, columns=["modello", "RMSE", "MAE", "copertura 95%", "RMSE / benchmark",
                                       "DM (MSE)", "p (MSE)", "DM (MAE)", "p (MAE)"]).set_index("modello")


def stability_table(build_model, series, dates):
    """Parametri stimati nelle due meta' del campione e z-test sulla differenza."""
    half = len(series) // 2
    b1, se1, b2, se2, z, p, _ = Stability_test(build_model, series, half).test()
    names = build_model().names
    idx = pd.MultiIndex.from_product([[f"{dates[0]:%Y-%m} – {dates[half - 1]:%Y-%m}",
                                       f"{dates[half]:%Y-%m} – {dates[-1]:%Y-%m}"], names])
    out = pd.DataFrame({"coef": np.r_[b1, b2], "SE": np.r_[se1, se2]}, index=idx)
    test = pd.DataFrame({"z (differenza)": z, "p-value": p}, index=names)
    return out, test


def price_forecast_table(model, last_date, h=12, z=1.96):
    """Previsione del prezzo da un modello per p = 100 log P: mediana exp(p/100) e intervallo al 95%."""
    mean, var = model.forecast(h)
    sd = np.sqrt(var)
    idx = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    return pd.DataFrame({"previsione": np.exp(mean / 100), "inf. 95%": np.exp((mean - z * sd) / 100),
                         "sup. 95%": np.exp((mean + z * sd) / 100)}, index=idx)


def validation_table(p, r):
    """Confronto con statsmodels: test di radice unitaria, Ljung-Box, Jarque-Bera, AR(1) e MA(1)."""
    import warnings

    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.stats.stattools import jarque_bera
    from statsmodels.tsa.arima.model import ARIMA as SM_ARIMA
    from statsmodels.tsa.stattools import adfuller, kpss

    warnings.filterwarnings("ignore")
    ar1_sm = sm.OLS(r[1:], sm.add_constant(r[:-1])).fit()
    ma1_sm = SM_ARIMA(r, order=(0, 0, 1), trend="c").fit()
    ar1, ma1 = ARMA(1, 0), ARMA(0, 1)
    ar1.train(r)
    ma1.train(r)
    L = int(np.floor(4 * (len(p) / 100) ** 0.25))
    rows = [
        ["ADF 'c' su p (q = 0)", ADF_test(p, "c", lag_selection=0).test()[0],
         adfuller(p, maxlag=0, regression="c", autolag=None)[0]],
        ["ADF 'c' su r (q = 0)", ADF_test(r, "c", lag_selection=0).test()[0],
         adfuller(r, maxlag=0, regression="c", autolag=None)[0]],
        ["KPSS 'c' su p", KPSS_test(p, regression="c").test()[0], kpss(p, regression="c", nlags=L)[0]],
        ["Ljung-Box r, m = 12", LjungBox_test(r, 12).test()[0], acorr_ljungbox(r, lags=[12])["lb_stat"].iloc[0]],
        ["Jarque-Bera r", JarqueBera_test(r).test()[0], jarque_bera(r)[0]],
        ["AR(1): costante", ar1.beta[0], ar1_sm.params[0]],
        ["AR(1): phi", ar1.beta[1], ar1_sm.params[1]],
        ["AR(1): SE(phi)", ar1.get_stats()["std_errors"][1], ar1_sm.bse[1]],
        ["MA(1): media", ma1.beta[0], ma1_sm.params[0]],
        ["MA(1): theta", ma1.beta[1], ma1_sm.params[1]],
    ]
    return pd.DataFrame(rows, columns=["quantità", "progetto", "statsmodels"]).set_index("quantità")
