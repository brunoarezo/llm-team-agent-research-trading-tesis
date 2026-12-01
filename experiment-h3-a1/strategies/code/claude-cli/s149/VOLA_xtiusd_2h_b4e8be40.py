import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 40, "int"),
    "k_exp": (1.2, 4.0, "float"),
    "pos_max": (0.1, 0.5, "float"),
    "hold_max": (2, 30, "int"),
    "norm_mult": (0.5, 1.5, "float"),
}


def indicators(df, n_atr, k_exp, pos_max, hold_max, norm_mult):
    rango = df["high"] - df["low"]
    media_rango = rango.rolling(n_atr, min_periods=n_atr).mean()
    close_pos = (df["close"] - df["low"]) / rango.replace(0, np.nan)
    ret = df["close"] - df["open"]

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["media_rango"] = media_rango
    out["close_pos"] = close_pos
    out["ret"] = ret
    out["umbral_expansion"] = k_exp * media_rango
    out["umbral_normalizacion"] = norm_mult * media_rango
    return out


def generate_signals(df, n_atr, k_exp, pos_max, hold_max, norm_mult):
    ind = indicators(df, n_atr, k_exp, pos_max, hold_max, norm_mult)
    n = len(df)

    expansion = ind["rango"] >= ind["umbral_expansion"]
    pos_baja = ind["close_pos"] <= pos_max
    retorno_neg = ind["ret"] < 0
    entry_signal_closed = (expansion & pos_baja & retorno_neg).to_numpy()

    normalizacion_closed = (ind["rango"] <= ind["umbral_normalizacion"]).to_numpy()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(1, n):
        # Toda decisión tomada en la apertura de la barra i se basa
        # exclusivamente en información de la barra ya cerrada i-1.
        if not in_position:
            if entry_signal_closed[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if normalizacion_closed[i - 1] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits