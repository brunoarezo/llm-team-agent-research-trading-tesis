import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_z(df_a, df_b, lookback, z_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(lookback)
    ret_b = log_b - log_b.shift(lookback)

    spread = ret_a - ret_b

    media = spread.rolling(window=z_win, min_periods=z_win).mean()
    sigma = spread.rolling(window=z_win, min_periods=z_win).std(ddof=0)

    z = (spread - media) / sigma.replace(0.0, np.nan)

    return spread, media, sigma, z


def indicators(df_a, df_b, lookback, z_win, z_entry, z_exit, hold_max):
    spread, media, sigma, z = _spread_z(df_a, df_b, lookback, z_win)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(lookback)
    out["ret_b"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(lookback)
    out["spread"] = spread
    out["spread_media"] = media
    out["spread_sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_win, z_entry, z_exit, hold_max):
    _, _, _, z = _spread_z(df_a, df_b, lookback, z_win)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto