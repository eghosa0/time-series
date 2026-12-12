import numpy as np
from scipy.optimize import least_squares

from presentation.scripts.metrics import gaussian_loglik, information_criteria
from presentation.scripts.statis import Stats


def lag_matrix(x, lags, start):
    """Righe t = start, ..., T-1; colonne x_{t-1}, ..., x_{t-lags}."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    if lags == 0:
        return np.empty((T - start, 0))
    return np.column_stack([x[start - j:T - j] for j in range(1, lags + 1)])


def ols(X, Y):
    return np.linalg.inv(X.T @ X) @ X.T @ Y


class TimeSerie:
    def __init__(self):
        self.beta = None
        self.X = None
        self.Y = None
        self.fitted = None
        self.stats = Stats()

    def next_row(self):
        return self.X[-1]

    def get_stats(self):
        if self.beta is None or self.fitted is None:
            raise ValueError("Model has not been trained yet. Please call 'train' first.")
        return self.stats.compute_stats(
            parameters=len(self.beta),
            X=self.X,
            Y=self.Y,
            predictions=self.fitted,
            X_new=self.next_row(),
        )

    def train(self, dataset):
        raise NotImplementedError


class ARMA(TimeSerie):
    """ARMA(p, q):  y_t = c + phi_1 y_{t-1} + ... + phi_p y_{t-p} + e_t + theta_1 e_{t-1} + ... + theta_q e_{t-q}.

    Stima per massima verosimiglianza condizionata (gaussiana), come nelle slide: gli shock
    precedenti l'inizio del campione sono posti a zero e si minimizza la somma dei quadrati
    dei residui ricorsivi. Con q = 0 la soluzione coincide con l'OLS.

    fixed: parametri fissati e non stimati, con i nomi 'const', 'ar1', ..., 'ma1', ...
    Esempio: il random walk e' un AR(1) con radice unitaria, ARMA(1, 0, fixed={'ar1': 1.0}).
    """

    def __init__(self, p, q, const=True, fixed=None):
        super().__init__()
        self.p, self.q, self.const = p, q, const
        self.fixed = dict(fixed or {})
        self.names_all = (["const"] if const else []) + [f"ar{i}" for i in range(1, p + 1)] \
            + [f"ma{j}" for j in range(1, q + 1)]
        unknown = set(self.fixed) - set(self.names_all)
        if unknown:
            raise ValueError(f"Parametri fissati non presenti nel modello: {unknown}")
        self.names = [n for n in self.names_all if n not in self.fixed]

    @classmethod
    def random_walk(cls, drift=True):
        """y_t = mu + y_{t-1} + e_t  (AR(1) con phi = 1); senza drift se drift=False."""
        return cls(1, 0, const=drift, fixed={"ar1": 1.0})

    def __repr__(self):
        fix = f", fixed={self.fixed}" if self.fixed else ""
        return f"ARMA({self.p},{self.q}, const={self.const}{fix})"

    # ------------------------------------------------------------------ parametri
    def _full(self, free_values):
        vals = dict(self.fixed)
        vals.update(dict(zip(self.names, np.atleast_1d(free_values))))
        c = float(vals.get("const", 0.0))
        phi = np.array([vals[f"ar{i}"] for i in range(1, self.p + 1)], dtype=float)
        theta = np.array([vals[f"ma{j}"] for j in range(1, self.q + 1)], dtype=float)
        return c, phi, theta

    def params(self):
        """Tutti i parametri (stimati e fissati) in un dizionario."""
        vals = dict(self.fixed)
        vals.update(dict(zip(self.names, self.beta)))
        return {n: float(vals[n]) for n in self.names_all}

    # ------------------------------------------------------------------ residui
    @staticmethod
    def _recursion(y, c, phi, theta, start):
        """e_t = y_t - c - sum phi_i y_{t-i} - sum theta_j e_{t-j}, per t >= start; e_t = 0 prima."""
        T = len(y)
        e = np.zeros(T)
        ar_part = y[start:] - c
        if len(phi):
            ar_part = ar_part - lag_matrix(y, len(phi), start) @ phi
        if len(theta) == 0:
            e[start:] = ar_part
            return e
        q = len(theta)
        for i, t in enumerate(range(start, T)):
            val = ar_part[i]
            for j in range(1, q + 1):
                val -= theta[j - 1] * e[t - j]
            e[t] = val
        return e

    def _hannan_rissanen(self, y, start):
        """Valori iniziali: AR lungo per stimare gli shock, poi OLS su ritardi di y e degli shock."""
        T = len(y)
        m = max(int(np.floor(np.log(T) ** 2)), 2 * max(self.p, self.q), 1)
        X1 = np.hstack([np.ones((T - m, 1)), lag_matrix(y, m, m)])
        eps = np.zeros(T)
        eps[m:] = y[m:] - X1 @ ols(X1, y[m:])
        s = max(start, m + self.q)
        cols = ([np.ones((T - s, 1))] if self.const else []) + [lag_matrix(y, self.p, s), lag_matrix(eps, self.q, s)]
        b = ols(np.hstack(cols), y[s:])
        full = dict(zip(self.names_all, b))
        return np.array([full[n] for n in self.names])

    # ------------------------------------------------------------------ stima
    def train(self, dataset, start=None):
        """start: prima osservazione usata nella verosimiglianza (default p).
        Per confrontare modelli con i criteri informativi usare lo stesso start per tutti."""
        y = np.asarray(dataset, dtype=float).ravel()
        self.y = y
        s = max(self.p, start or 0)
        self.start = s
        k = len(self.names)

        if k == 0:
            beta = np.empty(0)
            X = np.empty((len(y) - s, 0))
        elif self.q == 0:
            c0, phi0, _ = self._full(np.zeros(k))
            offset = c0 + (lag_matrix(y, self.p, s) @ phi0 if self.p else 0.0)
            cols = []
            if "const" in self.names:
                cols.append(np.ones(len(y) - s))
            for i in range(1, self.p + 1):
                if f"ar{i}" in self.names:
                    cols.append(y[s - i:len(y) - i])
            X = np.column_stack(cols)
            beta = ols(X, y[s:] - offset)
        else:
            x0 = self._hannan_rissanen(y, s) if not self.fixed else np.zeros(k)

            def resid(b):
                c, phi, theta = self._full(b)
                return self._recursion(y, c, phi, theta, s)[s:]

            sol = least_squares(resid, x0, method="lm")
            beta = sol.x
            X = -sol.jac

        self.beta = np.asarray(beta, dtype=float)
        self.c, self.phi, self.theta = self._full(self.beta)
        self.residuals_full = self._recursion(y, self.c, self.phi, self.theta, s)
        self.residuals = self.residuals_full[s:]
        self.Y = y[s:]
        self.fitted = self.Y - self.residuals
        self.X = X
        self.nobs = len(self.Y)
        self.sigma2 = float(self.residuals @ self.residuals / (self.nobs - k))
        self.loglik = gaussian_loglik(self.residuals)
        return self.fitted

    def next_row(self):
        full = {"const": 1.0}
        full.update({f"ar{i}": self.y[-i] for i in range(1, self.p + 1)})
        full.update({f"ma{j}": self.residuals_full[-j] for j in range(1, self.q + 1)})
        return np.array([full[n] for n in self.names])

    def information_criteria(self):
        """k = parametri stimati della media + la varianza sigma^2."""
        return information_criteria(self.loglik, len(self.names) + 1, self.nobs)

    # ------------------------------------------------------------------ proprieta'
    def roots(self):
        """Radici di 1 - phi_1 z - ... - phi_p z^p  e di  1 + theta_1 z + ... + theta_q z^q."""
        ar = np.roots(np.r_[-self.phi[::-1], 1.0]) if self.p > 0 else np.array([])
        ma = np.roots(np.r_[self.theta[::-1], 1.0]) if self.q > 0 else np.array([])
        return ar, ma

    def is_stationary(self):
        return bool(np.all(np.abs(self.roots()[0]) > 1.0 + 1e-8))

    def is_invertible(self):
        return bool(np.all(np.abs(self.roots()[1]) > 1.0 + 1e-8))

    def psi_weights(self, n):
        """Pesi della forma MA(infinito): psi_0 = 1, psi_j = theta_j + sum_i phi_i psi_{j-i}."""
        psi = np.zeros(n)
        psi[0] = 1.0
        for j in range(1, n):
            val = self.theta[j - 1] if j <= self.q else 0.0
            for i in range(1, min(j, self.p) + 1):
                val += self.phi[i - 1] * psi[j - i]
            psi[j] = val
        return psi

    # ------------------------------------------------------------------ previsione
    def forecast(self, h):
        """Previsione dinamica a h passi: shock futuri = 0, shock passati = residui stimati.
        Varianza dell'errore: sigma^2 * sum_{j<h} psi_j^2 (cresce senza limite con una radice unitaria)."""
        T = len(self.y)
        y_ext = list(self.y)
        e_ext = list(self.residuals_full)
        for k in range(h):
            t = T + k
            val = self.c
            for i in range(1, self.p + 1):
                val += self.phi[i - 1] * y_ext[t - i]
            for j in range(1, self.q + 1):
                val += self.theta[j - 1] * e_ext[t - j]
            y_ext.append(val)
            e_ext.append(0.0)
        psi = self.psi_weights(h)
        return np.array(y_ext[T:]), self.sigma2 * np.cumsum(psi**2)

    # ------------------------------------------------------------------ simulazione
    def simulate(self, n, seed=None, sigma=None, y0=None, burn=100):
        """Simula un percorso dal modello stimato con shock gaussiani.
        Se il modello non e' stazionario (es. random walk) parte da y0 senza burn-in."""
        rng = np.random.default_rng(seed)
        sd = np.sqrt(self.sigma2) if sigma is None else float(sigma)
        stationary = self.is_stationary()
        b = burn if stationary else 0
        m = max(self.p, self.q)
        start_value = (self.y[0] if y0 is None else y0) if not stationary else (y0 or 0.0)
        y = np.full(n + b + m, float(start_value))
        e = rng.normal(0.0, sd, size=n + b + m)
        e[:m] = 0.0
        for t in range(m, n + b + m):
            val = self.c + e[t]
            for i in range(1, self.p + 1):
                val += self.phi[i - 1] * y[t - i]
            for j in range(1, self.q + 1):
                val += self.theta[j - 1] * e[t - j]
            y[t] = val
        return y[b + m:]


def static_forecasts(build_model, y, n_test, window=None, z=1.96):
    """Previsioni statiche (a un passo) sulle ultime n_test osservazioni.
    Per ogni t il modello e' ristimato sui dati fino a t-1: finestra crescente (window=None)
    o mobile di lunghezza window. build_model() restituisce un modello nuovo."""
    y = np.asarray(y, dtype=float)
    T = len(y)
    pred, var = [], []
    for i in range(T - n_test, T):
        model = build_model()
        model.train(y[:i] if window is None else y[i - window:i])
        m, v = model.forecast(1)
        pred.append(m[0])
        var.append(v[0])
    pred, sd = np.array(pred), np.sqrt(var)
    actual = y[T - n_test:]
    return {"actual": actual, "pred": pred, "error": actual - pred,
            "lower": pred - z * sd, "upper": pred + z * sd}


def dynamic_forecasts(build_model, y, n_test, z=1.96):
    """Previsione dinamica sulle ultime n_test osservazioni: modello stimato fino a T - n_test
    e previsione a 1, 2, ..., n_test passi dalla stessa origine."""
    y = np.asarray(y, dtype=float)
    T = len(y)
    model = build_model()
    model.train(y[:T - n_test])
    pred, var = model.forecast(n_test)
    sd = np.sqrt(var)
    actual = y[T - n_test:]
    return {"actual": actual, "pred": pred, "error": actual - pred,
            "lower": pred - z * sd, "upper": pred + z * sd}
