import numpy as np


def skewness(x):
    c = np.asarray(x, dtype=float) - np.mean(x)
    m2 = np.mean(c**2)
    return 0.0 if m2 == 0 else float(np.mean(c**3) / m2**1.5)


def kurtosis(x):
    """Curtosi (non in eccesso): 3 per la normale."""
    c = np.asarray(x, dtype=float) - np.mean(x)
    m2 = np.mean(c**2)
    return 0.0 if m2 == 0 else float(np.mean(c**4) / m2**2)


def autocovariance(x, lag):
    """gamma_k = (1/T) * sum_{t=k+1}^{T} x_t x_{t-k}, con x gia' centrata."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    if lag == 0:
        return float(x @ x / T)
    return float(x[lag:] @ x[:-lag] / T)


def long_run_variance(x, lags):
    """sigma2_LR = gamma_0 + 2 * sum_{j=1}^{L} (1 - j/(L+1)) gamma_j  (pesi di Bartlett)."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    s2 = autocovariance(x, 0)
    for j in range(1, lags + 1):
        s2 += 2.0 * (1.0 - j / (lags + 1.0)) * autocovariance(x, j)
    return float(s2)


def newey_west_lags(T):
    """L = floor(4 * (T/100)^(1/4))."""
    return int(np.floor(4.0 * (T / 100.0) ** 0.25))


def annualize(mean, sd, h=12):
    """Regola della radice quadrata: mu_A = h mu, sigma_A = sqrt(h) sigma."""
    return h * mean, np.sqrt(h) * sd


# ----------------------------------------------------------------------
# Verosimiglianza gaussiana e criteri informativi (definizioni delle slide)
# ----------------------------------------------------------------------
def gaussian_loglik(residuals):
    """log L = -T/2 [log(2 pi) + log(sigma2) + 1], con sigma2 = RSS / T (stima ML)."""
    e = np.asarray(residuals, dtype=float)
    T = len(e)
    s2 = e @ e / T
    return float(-0.5 * T * (np.log(2 * np.pi) + np.log(s2) + 1.0))


def information_criteria(loglik, k, T):
    """AIC = -2/T log L + 2k/T,  BIC = -2/T log L + k log(T)/T,  HQ = -2/T log L + 2k log(log T)/T."""
    base = -2.0 * loglik / T
    return {
        "AIC": base + 2.0 * k / T,
        "BIC": base + k * np.log(T) / T,
        "HQ": base + 2.0 * k * np.log(np.log(T)) / T,
    }


# ----------------------------------------------------------------------
# Funzioni di perdita e metriche di previsione
# ----------------------------------------------------------------------
def mse(errors):
    e = np.asarray(errors, dtype=float)
    return float(np.mean(e**2))


def rmse(errors):
    return float(np.sqrt(mse(errors)))


def mae(errors):
    e = np.asarray(errors, dtype=float)
    return float(np.mean(np.abs(e)))


def coverage(actual, lower, upper):
    """Quota di osservazioni che cadono dentro l'intervallo di previsione."""
    a = np.asarray(actual, dtype=float)
    return float(np.mean((a >= np.asarray(lower)) & (a <= np.asarray(upper))))
