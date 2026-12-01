import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "vol_n": (10, 60, "int"),
    "z_window": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _direccion_normalizada(close, lookback, vol_n):
    ret1 = close.pct_change()
    vol = ret1.rolling(vol_n).std()
    momentum = close / close.shift(lookback) - 1.0
    return momentum / vol


def indicators(df_a, df_b, lookback, vol_n, z_window, z_entry, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    d1 = _direccion_normalizada(close_a, lookback, vol_n)
    d2 = _direccion_normalizada(close_b, lookback, vol_n)

    s = d1 - d2
    media_s = s.rolling(z_window).mean()
    std_s = s.rolling(z_window).std()
    z = (s - media_s) / std_s

    out = pd.DataFrame(index=close_a.index)
    out["d1"] = d1
    out["d2"] = d2
    out["s"] = s
    out["media_s"] = media_s
    out["std_s"] = std_s
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, vol_n, z_window, z_entry, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_n, z_window, z_entry, hold_max)
    z = ind["z"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        z_prev = z_vals[i - 1] if i > 0 and valid[i - 1] else np.nan

        if posicion == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_cero = False
            if not np.isnan(z_prev):
                if posicion == 1 and (z_prev < 0 and zi >= 0):
                    cruce_cero = True
                elif posicion == -1 and (z_prev > 0 and zi <= 0):
                    cruce_cero = True

            tiempo_agotado = barras_en_pos >= hold_max

            if cruce_cero or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto