import numpy as np


class Stats:
    """Statistiche di una stima a minimi quadrati (OLS o minimi quadrati condizionati).

    X e' la matrice delle derivate dei valori stimati rispetto ai parametri: per un AR
    coincide con la matrice dei regressori, per un modello con parte MA e' il suo
    analogo (approssimazione di Gauss-Newton). Var(beta) = sigma^2 (X'X)^{-1}.
    """

    def __init__(self):
        self.stats = {}

    def compute_stats(self, parameters, X, Y, predictions, X_new):
        self.parameters = parameters
        self.X = X
        self.Y = Y
        self.predictions = predictions
        self.X_new = X_new
        self.stats["residuals"] = self.get_residuals()
        self.stats["residual_variance"] = self.get_variance()
        self.stats["parameter_variance"] = self.get_parameters_variance()
        self.stats["std_errors"] = np.sqrt(np.diag(self.stats["parameter_variance"]))
        self.stats["forecast_error_variance"] = self.forecast_error_variance()
        return self.stats

    def get_residuals(self):
        return self.Y - self.predictions

    def get_variance(self):
        res = self.get_residuals()
        return float(res @ res / (len(self.Y) - self.parameters))

    def get_parameters_variance(self):
        if self.parameters == 0:
            return np.zeros((0, 0))
        return self.get_variance() * np.linalg.inv(self.X.T @ self.X)

    def forecast_error_variance(self):
        """sigma^2 (1 + x' (X'X)^{-1} x), con x riga dei regressori del periodo T+1."""
        var = self.get_variance()
        if self.parameters == 0:
            return var
        x_new = np.asarray(self.X_new, dtype=float).reshape(1, -1)
        return float(np.squeeze(x_new @ self.get_parameters_variance() @ x_new.T + var))

    def __str__(self):
        return f"Metrics: {self.stats}"
