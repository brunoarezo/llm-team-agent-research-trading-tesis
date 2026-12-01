import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_corto": (5, 20, "int"),
    "vol_largo": (20, 80, "int"),
    "vol_lag": (2, 15, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, vol_corto, vol_largo, vol_lag, exp_mult, hold_max):
    close = df["close"]
    ret = close.pct_change()

    realized_vol = ret.rolling(vol_corto).std()
    vol_media_larga = realized_vol.rolling(vol_largo).mean()

    ratio_vol = realized_vol / vol_media_larga

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_media_larga"] = vol_media_larga
    out["ratio_vol"] = ratio_vol
    out["ratio_vol_lag"] = ratio_vol.shift(vol_lag)
    out["close_lag"] = close.shift(vol_lag)
    return out


def generate_signals(df, vol_corto, vol_largo, vol_lag, exp_mult, hold_max):
    ind = indicators(df, vol_corto, vol_largo, vol_lag, exp_mult, hold_max)

    realized_vol = ind["realized_vol"]
    vol_media_larga = ind["vol_media_larga"]
    ratio_vol = ind["ratio_vol"]
    ratio_vol_lag = ind["ratio_vol_lag"]
    close_lag = ind["close_lag"]

    expansion_previa = ratio_vol_lag >= exp_mult
    contraccion_actual = ratio_vol < ratio_vol_lag
    precio_recuperando = df["close"] > close_lag

    entries = expansion_previa & contraccion_actual & precio_recuperando
    entries = entries.fillna(False)

    salida_normalizada = realized_vol < vol_media_larga
    salida_normalizada = salida_normalizada.fillna(False)

    exits = salida_normalizada.copy()

    barras_desde_entrada = pd.Series(np.nan, index=df.index)
    contador = np.inf
    contador_arr = np.full(len(df), False)
    cuenta = None
    for i in range(len(df)):
        if entries.iloc[i]:
            cuenta = 0
        elif cuenta is not None:
            cuenta += 1

        if cuenta is not None and cuenta >= hold_max:
            contador_arr[i] = True
            cuenta = None

    exits = exits | pd.Series(contador_arr, index=df.index)

    return entries, exits