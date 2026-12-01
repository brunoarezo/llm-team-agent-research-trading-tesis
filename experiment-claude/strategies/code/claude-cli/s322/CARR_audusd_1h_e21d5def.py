import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (50, 250, "int"),
    "n_corta": (5, 30, "int"),
    "k_retroceso": (3, 15, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_tendencia, n_corta, k_retroceso, hold_max):
    close = df["close"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia).mean()
    ema_corta = close.ewm(span=n_corta, adjust=False).mean()
    min_k = low.rolling(k_retroceso).min()

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["ema_corta"] = ema_corta
    out["min_k"] = min_k
    out["dist_sma"] = close - sma_tendencia
    out["dist_ema"] = close - ema_corta
    return out


def generate_signals(df, n_tendencia, n_corta, k_retroceso, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_tendencia, n_corta, k_retroceso, hold_max)
    sma_tendencia = ind["sma_tendencia"]
    ema_corta = ind["ema_corta"]
    min_k = ind["min_k"]

    tendencia_alcista = close > sma_tendencia
    retroceso = close < ema_corta
    minimo_local = low <= min_k

    raw_entry = (tendencia_alcista & retroceso & minimo_local).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    ema_vals = ema_corta.values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            salida_condicion = (not np.isnan(ema_vals[i])) and (close_vals[i] > ema_vals[i])
            salida_tiempo = bars_in_trade >= hold_max
            if salida_condicion or salida_tiempo:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits