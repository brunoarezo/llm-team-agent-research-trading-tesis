import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "stop_z": (3.0, 6.0, "float"),
}


def _spread_and_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b_inv = -np.log(df_b["close"])
    spread = log_a - log_b_inv

    media = spread.rolling(ventana, min_periods=ventana).mean().shift(1)
    std = spread.rolling(ventana, min_periods=ventana).std().shift(1)
    spread_prev = spread.shift(1)

    z = (spread_prev - media) / std

    std_percentil20 = std.rolling(500, min_periods=50).quantile(0.20)

    return spread, media, std, z, std_percentil20


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, stop_z):
    spread, media, std, z, std_percentil20 = _spread_and_z(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["std_spread"] = std
    out["z"] = z
    out["std_percentil20"] = std_percentil20
    out["vol_suficiente"] = std > std_percentil20
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, stop_z):
    spread, media, std, z, std_percentil20 = _spread_and_z(df_a, df_b, ventana)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    vol_ok = (std > std_percentil20).fillna(False)
    z_vals = z.values
    vol_ok_vals = vol_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        vi = vol_ok_vals[i]

        if posicion == 0:
            if zi < -entry_z and vi:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > entry_z and vi:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -exit_z:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif zi < -stop_z:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= exit_z:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif zi > stop_z:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto