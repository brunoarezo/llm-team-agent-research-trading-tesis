import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "k_expansion": (1.2, 3.0, "float"),
    "umbral_recuperacion": (0.4, 0.8, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, n_rango, k_expansion, umbral_recuperacion, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango_rel = (high - low) / close
    rango_rel_media = rango_rel.rolling(window=n_rango, min_periods=n_rango).mean()

    denom = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / denom
    posicion_cierre = posicion_cierre.fillna(0.0)

    retorno_barra = close - open_

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["rango_rel_media"] = rango_rel_media
    out["posicion_cierre"] = posicion_cierre
    out["retorno_barra"] = retorno_barra
    out["expansion_ratio"] = rango_rel / rango_rel_media
    return out


def generate_signals(df, n_rango, k_expansion, umbral_recuperacion, hold_max):
    ind = indicators(df, n_rango, k_expansion, umbral_recuperacion, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    expansion_ok = ind["rango_rel"] > (k_expansion * ind["rango_rel_media"])
    barra_bajista = ind["retorno_barra"] < 0
    recuperacion_ok = ind["posicion_cierre"] > umbral_recuperacion

    entries = expansion_ok & barra_bajista & recuperacion_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        entry_low = low_vals[i]
        limite = min(i + hold_max, n - 1)
        exit_pos = None
        for j in range(i + 1, limite + 1):
            if close_vals[j] > entry_high or close_vals[j] < entry_low:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limite
        exits.iloc[exit_pos] = True

    return entries, exits