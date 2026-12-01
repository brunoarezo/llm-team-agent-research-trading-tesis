import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_len": (8, 100, "int"),
    "drift_len": (300, 4500, "int"),
    "k_sigma": (0.25, 2.0, "float"),
    "max_hold": (5, 90, "int"),
}


def indicators(df, mom_len, drift_len, k_sigma, max_hold):
    close = df["close"]
    log_close = np.log(close)

    # Retorno logarítmico de mom_len barras
    r = log_close - log_close.shift(mom_len)

    # Volatilidad de retornos de barra (log-returns de 1 barra) sobre mom_len
    bar_ret = log_close.diff()
    sigma = bar_ret.rolling(window=mom_len, min_periods=mom_len).std()

    # Momentum normalizado por volatilidad
    denom = sigma * math.sqrt(mom_len)
    m = r / denom.replace(0.0, np.nan)

    # Deriva de largo plazo del propio m: media y desviación móviles (ventana larga, no expansiva)
    min_p = max(30, drift_len // 5)
    mu = m.rolling(window=drift_len, min_periods=min_p).mean()
    s = m.rolling(window=drift_len, min_periods=min_p).std()

    threshold = mu + k_sigma * s

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["mu"] = mu
    out["s"] = s
    out["threshold"] = threshold
    return out


def generate_signals(df, mom_len, drift_len, k_sigma, max_hold):
    ind = indicators(df, mom_len, drift_len, k_sigma, max_hold)

    m = ind["m"]
    mu = ind["mu"]
    threshold = ind["threshold"]

    valid = m.notna() & mu.notna() & threshold.notna()

    raw_entry = (m > threshold) & valid
    raw_below_mu = (m < mu) & valid

    # Desplazar una barra: la decisión se toma sobre la barra cerrada anterior
    entry_signal = raw_entry.shift(1).fillna(False)
    below_mu_signal = raw_below_mu.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_signal.to_numpy()
    exit_cond_vals = below_mu_signal.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_cond_vals[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits