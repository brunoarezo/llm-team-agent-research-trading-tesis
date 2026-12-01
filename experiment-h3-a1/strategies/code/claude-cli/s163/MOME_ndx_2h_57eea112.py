import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (10, 50, "int"),
    "n_er": (10, 50, "int"),
    "er_min": (0.2, 0.6, "float"),
    "er_decay": (0.4, 0.9, "float"),
}


def indicators(df, n_mom, n_er, er_min, er_decay):
    close = df["close"]

    # Momentum: cambio neto sobre n_mom barras y SMA de referencia
    momentum = close - close.shift(n_mom)
    sma_mom = close.rolling(n_mom).mean()

    # Eficiencia de Kaufman (ER) sobre n_er barras, solo con datos pasados/actuales
    net_change = (close - close.shift(n_er)).abs()
    abs_diffs = close.diff().abs()
    path_sum = abs_diffs.rolling(n_er).sum()
    er = net_change / path_sum.replace(0, np.nan)
    er = er.fillna(0.0)

    er_threshold_exit = er_min * er_decay

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["sma_mom"] = sma_mom
    out["close_lag_mom"] = close.shift(n_mom)
    out["er"] = er
    out["er_min"] = er_min
    out["er_exit_threshold"] = er_threshold_exit

    return out


def generate_signals(df, n_mom, n_er, er_min, er_decay):
    close = df["close"]
    ind = indicators(df, n_mom, n_er, er_min, er_decay)

    close_lag = ind["close_lag_mom"]
    er = ind["er"]
    sma_mom = ind["sma_mom"]
    er_exit_threshold = ind["er_exit_threshold"]

    valid = close_lag.notna() & er.notna() & sma_mom.notna()

    momentum_positivo = close > close_lag
    trayectoria_eficiente = er > er_min
    sobre_media = close > sma_mom

    entries = valid & momentum_positivo & trayectoria_eficiente & sobre_media

    momentum_invertido = close < close_lag
    eficiencia_degradada = er < er_exit_threshold

    exits = valid & (momentum_invertido | eficiencia_degradada)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits