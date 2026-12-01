import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (2, 12, "int"),
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_and_z(df_a, df_b, n_ret, ventana):
    log_ret_a = np.log(df_a["close"]).diff()
    log_ret_b = np.log(df_b["close"]).diff()

    ret_n_a = log_ret_a.rolling(window=n_ret, min_periods=n_ret).sum()
    ret_n_b = log_ret_b.rolling(window=n_ret, min_periods=n_ret).sum()

    beta = 0.5
    spread = ret_n_a - beta * ret_n_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    return ret_n_a, ret_n_b, spread, media, std, z


def indicators(df_a, df_b, n_ret, ventana, z_entry, z_stop, hold_max):
    ret_n_a, ret_n_b, spread, media, std, z = _spread_and_z(df_a, df_b, n_ret, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["ret_n_a"] = ret_n_a
    out["ret_n_b"] = ret_n_b
    out["spread"] = spread
    out["media_spread"] = media
    out["std_spread"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ret, ventana, z_entry, z_stop, hold_max):
    _, _, _, _, _, z = _spread_and_z(df_a, df_b, n_ret, ventana)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            salir = (zi >= 0) or (bars_in_pos >= hold_max) or (zi < -z_stop)
            if salir:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            salir = (zi <= 0) or (bars_in_pos >= hold_max) or (zi > z_stop)
            if salir:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto