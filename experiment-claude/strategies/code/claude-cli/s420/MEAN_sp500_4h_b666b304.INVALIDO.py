import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_atr": (0.5, 3.5, "float"),
    "vol_window": (10, 100, "int"),
    "umbral_cierre": (0.35, 0.75, "float"),
    "media_window": (10, 150, "int"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, k_atr, vol_window, umbral_cierre, media_window, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low).replace(0, np.nan)
    close_rel = (close - low) / rng

    bar_ret = close / open_ - 1.0

    # Volatilidad de los retornos intrabarra, usando solo barras ya cerradas
    # (rolling estándar: la ventana termina en la barra actual, que ya está
    # cerrada en el momento de evaluar la señal).
    vol_rodante = bar_ret.rolling(window=vol_window, min_periods=vol_window).std()

    media_movil = close.rolling(window=media_window, min_periods=media_window).mean()

    umbral_caida = -k_atr * vol_rodante

    out = pd.DataFrame(index=df.index)
    out["close_rel"] = close_rel
    out["bar_ret"] = bar_ret
    out["vol_rodante"] = vol_rodante
    out["umbral_caida"] = umbral_caida
    out["media_movil"] = media_movil
    return out


def generate_signals(df, k_atr, vol_window, umbral_cierre, media_window, hold_max):
    ind = indicators(df, k_atr, vol_window, umbral_cierre, media_window, hold_max)

    close = df["close"]
    high = df["high"]

    cond_caida = ind["bar_ret"] < ind["umbral_caida"]
    cond_absorcion = ind["close_rel"] > umbral_cierre
    cond_descuento = close < ind["media_movil"]

    raw_entry = (cond_caida & cond_absorcion & cond_descuento).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    close_vals = close.values
    high_vals = high.values
    raw_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_vals[i] > entry_high or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
            continue

        if raw_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_high = high_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits