import numpy as np
from scipy import stats

from presentation.scripts.metrics import kurtosis, long_run_variance, newey_west_lags, skewness

ADF_COEF = {
    "n": (-1.94100, -0.2686, -3.365, 31.223),
    "c": (-2.86154, -2.8903, -4.234, -40.04),
    "ct": (-3.41049, -4.3904, -9.036, -45.374),
}

KPSS_CRIT = {"c": 0.463, "ct": 0.146}


def adf_critical_value(regression, nobs):
    b = ADF_COEF[regression]
    return b[0] + b[1] / nobs + b[2] / nobs**2 + b[3] / nobs**3


class ADF_test:
    """Dickey-Fuller aumentato:
        dy_t = mu + beta t + rho y_{t-1} + sum_{j=1}^{q} delta_j dy_{t-j} + e_t
    H0: rho = 0 (radice unitaria), H1: rho < 0. Si rifiuta nella coda sinistra.

    regression: 'n' (nessuna componente deterministica), 'c' (costante), 'ct' (costante e trend).
    lag_selection:
      't-stat' -> procedura delle slide: si parte da q = max_lag e si riduce q finche'
                  delta_q non e' significativo al 5%;
      'aic'    -> minimo AIC, con tutti i modelli stimati sullo stesso campione;
      intero   -> q fissato.
    """

    def __init__(self, series, regression="ct", max_lag=12, lag_selection="t-stat"):
        self.series = np.asarray(series, dtype=float)
        self.regression = regression
        self.max_lag = max_lag
        self.lag_selection = lag_selection

    def _fit(self, lag, start):
        y = self.series
        dy = np.diff(y)
        T = len(dy)
        n_obs = T - start
        cols, names = [], []
        if self.regression in ("c", "ct"):
            cols.append(np.ones(n_obs))
            names.append("mu")
        if self.regression == "ct":
            cols.append(np.arange(start + 1, T + 1, dtype=float))
            names.append("beta (trend)")
        cols.append(y[start:-1])
        names.append("rho")
        for i in range(1, lag + 1):
            cols.append(dy[start - i:T - i])
            names.append(f"delta_{i}")
        X = np.column_stack(cols)
        Y = dy[start:]
        XtX_inv = np.linalg.inv(X.T @ X)
        b = XtX_inv @ X.T @ Y
        res = Y - X @ b
        k = X.shape[1]
        s2 = float(res @ res / (n_obs - k))
        se = np.sqrt(np.diag(s2 * XtX_inv))
        aic = np.log(res @ res / n_obs) + 2.0 * k / n_obs
        return {"names": names, "coef": b, "se": se, "t": b / se, "aic": float(aic), "nobs": n_obs}

    def test(self):
        if isinstance(self.lag_selection, (int, np.integer)):
            lag = int(self.lag_selection)
        elif self.lag_selection == "aic":
            aics = [self._fit(q, self.max_lag)["aic"] for q in range(self.max_lag + 1)]
            lag = int(np.argmin(aics))
        else:
            lag = self.max_lag
            while lag > 0 and abs(self._fit(lag, lag)["t"][-1]) <= 1.96:
                lag -= 1

        fit = self._fit(lag, lag)
        self.lag, self.nobs, self.fit = lag, fit["nobs"], fit
        j = fit["names"].index("rho")
        stat = float(fit["t"][j])
        self.crit = adf_critical_value(self.regression, self.nobs)
        stationary = bool(stat < self.crit)

        r = self.regression
        if stationary:
            verdict = f"H0 rifiutata (ADF={stat:.3f} < {self.crit:.3f}, q={lag}, '{r}'): nessuna radice unitaria."
        else:
            verdict = f"H0 non rifiutata (ADF={stat:.3f} >= {self.crit:.3f}, q={lag}, '{r}'): radice unitaria."
        return stat, stationary, verdict


class KPSS_test:
    """KPSS. H0: stazionarieta' (attorno a una media 'c' o a un trend 'ct').
    eta = sum S_t^2 / (T^2 sigma2_LR), S_t somme parziali dei residui. Si rifiuta nella coda destra."""

    def __init__(self, series, nlags=None, regression="c"):
        self.series = np.asarray(series, dtype=float)
        self.nlags = nlags
        self.regression = regression

    def test(self):
        y = self.series
        T = len(y)
        X = np.ones((T, 1))
        if self.regression == "ct":
            X = np.column_stack([X, np.arange(1, T + 1, dtype=float)])
        res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        S = np.cumsum(res)
        self.lags = newey_west_lags(T) if self.nlags is None else self.nlags
        stat = float(np.sum(S**2) / (T**2 * long_run_variance(res, self.lags)))
        self.crit = KPSS_CRIT[self.regression]
        stationary = bool(stat < self.crit)
        r = self.regression
        if stationary:
            verdict = f"H0 non rifiutata (KPSS={stat:.3f} < {self.crit}, '{r}'): stazionaria."
        else:
            verdict = f"H0 rifiutata (KPSS={stat:.3f} >= {self.crit}, '{r}'): non stazionaria."
        return stat, stationary, verdict


class Trend_test:
    """t-test con errori standard di Newey-West (HAC).
    kind='drift': H0 E[x_t] = 0, con x_t serie differenziata (c'e' un drift?).
    kind='trend': H0 b = 0 in x_t = a + b t + u_t."""

    def __init__(self, series, kind="drift", nlags=None):
        self.series = np.asarray(series, dtype=float)
        self.kind = kind
        self.nlags = nlags

    def test(self):
        x = self.series
        T = len(x)
        L = newey_west_lags(T) if self.nlags is None else self.nlags
        if self.kind == "drift":
            est = float(np.mean(x))
            se = float(np.sqrt(long_run_variance(x, L) / T))
        else:
            X = np.column_stack([np.ones(T), np.arange(1, T + 1, dtype=float)])
            XtX_inv = np.linalg.inv(X.T @ X)
            b = XtX_inv @ X.T @ x
            g = X * (x - X @ b)[:, None]
            S = g.T @ g
            for j in range(1, L + 1):
                G = g[j:].T @ g[:-j]
                S += (1.0 - j / (L + 1.0)) * (G + G.T)
            est = float(b[1])
            se = float(np.sqrt((XtX_inv @ S @ XtX_inv)[1, 1]))
        t_stat = est / se
        p_value = float(2 * stats.norm.sf(abs(t_stat)))
        self.estimate, self.se = est, se
        significant = p_value < 0.05
        what = "drift" if self.kind == "drift" else "trend"
        verdict = (f"{what} = {est:.4f} (SE HAC {se:.4f}), t = {t_stat:.3f}, p = {p_value:.3f}: "
                   + ("significativo." if significant else "non significativo."))
        return t_stat, p_value, significant, verdict


class Moments_test:
    """Test separati su asimmetria e curtosi (slide):  Sk / sqrt(6/T) ~ N(0,1),  (K - 3) / sqrt(24/T) ~ N(0,1)."""

    def __init__(self, series):
        self.series = np.asarray(series, dtype=float)

    def test(self):
        T = len(self.series)
        sk, k = skewness(self.series), kurtosis(self.series)
        z_sk, z_k = sk / np.sqrt(6.0 / T), (k - 3.0) / np.sqrt(24.0 / T)
        p_sk, p_k = 2 * stats.norm.sf(abs(z_sk)), 2 * stats.norm.sf(abs(z_k))
        return {"skewness": sk, "z_skew": z_sk, "p_skew": p_sk,
                "kurtosis": k, "z_kurt": z_k, "p_kurt": p_k}


class JarqueBera_test:
    """JB = T/6 Sk^2 + T/24 (K - 3)^2  ~  chi2(2) sotto normalita'."""

    def __init__(self, residuals):
        self.residuals = np.asarray(residuals, dtype=float)

    def test(self):
        T = len(self.residuals)
        s, k = skewness(self.residuals), kurtosis(self.residuals)
        jb = T / 6.0 * s**2 + T / 24.0 * (k - 3.0) ** 2
        crit = float(stats.chi2.ppf(0.95, 2))
        p_value = float(stats.chi2.sf(jb, 2))
        ok = jb <= crit
        verdict = f"JB={jb:.3f} (crit={crit:.3f}, p={p_value:.3f}, Sk={s:.3f}, K={k:.3f}) -> normalita' {'non rifiutata' if ok else 'rifiutata'}"
        return jb, p_value, ok, verdict


class ACF_test:
    """ACF campionaria rho_k = gamma_k / gamma_0.
    bounds: bande di Bartlett, al ritardo k SE = sqrt((1 + 2 sum_{j<k} rho_j^2) / T) (H0: MA(k-1)).
    wn_bound: 1.96 / sqrt(T) (H0: rumore bianco, test sul singolo ritardo).
    q suggerito = primo ritardo non significativo meno 1."""

    def __init__(self, series, nlags=24):
        self.series = np.asarray(series, dtype=float)
        self.nlags = min(nlags, len(self.series) - 1)

    def test(self):
        y = self.series - np.mean(self.series)
        T = len(y)
        denom = float(y @ y)
        v = np.ones(self.nlags + 1)
        for k in range(1, self.nlags + 1):
            v[k] = float(y[k:] @ y[:-k] / denom)
        b = np.zeros(self.nlags + 1)
        for k in range(1, self.nlags + 1):
            b[k] = 1.96 * np.sqrt((1.0 + 2.0 * np.sum(v[1:k] ** 2)) / T)
        self.values, self.bounds, self.wn_bound = v, b, 1.96 / np.sqrt(T)
        for k in range(1, self.nlags + 1):
            if abs(v[k]) <= b[k]:
                return k - 1
        return self.nlags


class PACF_test:
    """PACF: phi_kk = ultimo coefficiente dell'AR(k) stimato con OLS.
    Banda 1.96/sqrt(T) (Quenouille). p suggerito = primo ritardo non significativo meno 1."""

    def __init__(self, series, nlags=24):
        self.series = np.asarray(series, dtype=float).ravel()
        self.nlags = min(nlags, len(self.series) // 2 - 1)

    def test(self):
        y = self.series
        n = len(y)
        v = np.ones(self.nlags + 1)
        for k in range(1, self.nlags + 1):
            X = np.column_stack([np.ones(n - k)] + [y[k - j:n - j] for j in range(1, k + 1)])
            v[k] = float(np.linalg.lstsq(X, y[k:], rcond=None)[0][-1])
        self.values, self.bound = v, 1.96 / np.sqrt(n)
        for k in range(1, self.nlags + 1):
            if abs(v[k]) <= self.bound:
                return k - 1
        return self.nlags


class LjungBox_test:
    """Q(m) = T(T+2) sum_{k=1}^{m} rho_k^2 / (T-k) ~ chi2(dof).
    dof = m su una serie osservata, m - p - q sui residui di un ARMA(p, q)."""

    def __init__(self, residuals, lags=12, dof=None):
        self.residuals = np.asarray(residuals, dtype=float)
        self.lags = lags
        self.dof = lags if dof is None else dof

    def test(self):
        c = self.residuals - np.mean(self.residuals)
        T = len(c)
        denom = c @ c
        rhos = np.array([c[k:] @ c[:-k] / denom for k in range(1, self.lags + 1)])
        q = float(T * (T + 2.0) * np.sum(rhos**2 / (T - np.arange(1, self.lags + 1))))
        self.crit = float(stats.chi2.ppf(0.95, self.dof)) if self.dof > 0 else np.nan
        p_value = float(stats.chi2.sf(q, self.dof)) if self.dof > 0 else np.nan
        return q, p_value, bool(q <= self.crit) if self.dof > 0 else None


def ljung_box_pvalues(series, max_lag=24, n_params=0):
    """p-value del Ljung-Box per m = 1, ..., max_lag (NaN dove m <= n_params)."""
    out = []
    for m in range(1, max_lag + 1):
        dof = m - n_params
        out.append(LjungBox_test(series, m, dof).test()[1] if dof > 0 else np.nan)
    return np.array(out)


class T_test:
    """z-test sui parametri stimati: z = beta / SE(beta), SE da sigma^2 (X'X)^{-1}.
    Per la stima di massima verosimiglianza la distribuzione asintotica e' normale."""

    def __init__(self, model):
        self.model = model

    def test(self):
        se = self.model.get_stats()["std_errors"]
        z = self.model.beta / se
        p = 2 * stats.norm.sf(np.abs(z))
        return z, p, p < 0.05


class Stability_test:
    """Stabilita' dei parametri: stima su due sottocampioni e z = (b1 - b2) / sqrt(SE1^2 + SE2^2)."""

    def __init__(self, build_model, series, split):
        self.build_model = build_model
        self.series = np.asarray(series, dtype=float)
        self.split = split

    def test(self):
        m1, m2 = self.build_model(), self.build_model()
        m1.train(self.series[: self.split])
        m2.train(self.series[self.split:])
        se1, se2 = m1.get_stats()["std_errors"], m2.get_stats()["std_errors"]
        z = (m1.beta - m2.beta) / np.sqrt(se1**2 + se2**2)
        p = 2 * stats.norm.sf(np.abs(z))
        return m1.beta, se1, m2.beta, se2, z, p, bool(np.all(p >= 0.05))


class DieboldMariano_test:
    """H0: uguale capacita' predittiva, E[L(e_A) - L(e_B)] = 0.
    DM = mean(d) / sqrt(sigma2_F / M), con d_t = L(e_A,t) - L(e_B,t) e sigma2_F varianza di lungo
    periodo di d con l = floor(M^(1/3)) ritardi (slide; pesi di Bartlett per avere sigma2_F > 0).
    DM < 0: il modello A prevede meglio."""

    def __init__(self, e_a, e_b, loss="mse", lags=None):
        self.e_a = np.asarray(e_a, dtype=float)
        self.e_b = np.asarray(e_b, dtype=float)
        self.loss = loss
        self.lags = lags

    def test(self):
        L = (lambda e: e**2) if self.loss == "mse" else np.abs
        d = L(self.e_a) - L(self.e_b)
        M = len(d)
        lags = int(np.floor(M ** (1 / 3))) if self.lags is None else self.lags
        dm = float(np.mean(d) / np.sqrt(long_run_variance(d, lags) / M))
        p_two = float(2 * stats.norm.sf(abs(dm)))
        verdict = f"DM ({self.loss.upper()}) = {dm:.3f}, p = {p_two:.3f}: " + (
            "capacita' predittiva diversa." if p_two < 0.05 else "nessuna differenza significativa.")
        return dm, p_two, verdict
