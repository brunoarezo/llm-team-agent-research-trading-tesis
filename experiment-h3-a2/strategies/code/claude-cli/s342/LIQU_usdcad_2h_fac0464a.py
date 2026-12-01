import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 30, "int"),
    "mult_rango": (1.1, 2.5, "float"),
    "rec_min": (0.5, 0.9, "float"),
    "hold_max": (3, 20, "int"),
    "stop_mult": (0.5, 3.0, "float"),
}


def indicators(df, atr_window, mult_rango, rec_min, hold_max, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rango = (high - low)
    rango_medio = rango.rolling(atr_window).mean()

    # secuencia de tres cierres descendentes consecutivos
    down1 = close < close.shift(1)
    down2 = close.shift(1) < close.shift(2)
    down3 = close.shift(2) < close.shift(3)
    secuencia_bajista = (down1 & down2 & down3).astype(float)

    expansion_rango = rango / rango_medio

    recuperacion = (close - low) / (high - low)

    max_prev3 = close.shift(1).rolling(3).max()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["expansion_rango"] = expansion_rango
    out["secuencia_bajista"] = secuencia_bajista
    out["recuperacion"] = recuperacion
    out["max_prev3"] = max_prev3
    return out


def generate_signals(df, atr_window, mult_rango, rec_min, hold_max, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, atr_window, mult_rango, rec_min, hold_max, stop_mult)

    cond_a = ind["secuencia_bajista"] == 1.0
    cond_b = ind["expansion_rango"] > mult_rango
    cond_c = ind["recuperacion"] > rec_min

    entries = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["rango_medio"]  # proxy de ATR ya calculado como media del rango

    entry_idxs = np.flatnonzero(entries.to_numpy())

    for i in entry_idxs:
        objetivo = ind["max_prev3"].iloc[i]
        stop_ref = low.iloc[i] - stop_mult * (atr.iloc[i] if not np.isnan(atr.iloc[i]) else 0.0)

        limite = min(i + hold_max, n - 1)
        for j in range(i + 1, limite + 1):
            if not np.isnan(objetivo) and close.iloc[j] > objetivo:
                exits.iloc[j] = True
                break
            if close.iloc[j] < stop_ref:
                exits.iloc[j] = True
                break
            if j == limite:
                exits.iloc[j] = True
                break

    return entries, exits