import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_norm": (10, 80, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, vent_norm):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    cum_a = ret_a.rolling(vent_norm).sum()
    cum_b = ret_b.rolling(vent_norm).sum()

    spread = cum_a - cum_b
    media = spread.rolling(vent_norm).mean()
    desv = spread.rolling(vent_norm).std()

    z = (spread - media) / desv.replace(0, np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, vent_norm, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread, media, desv, z = _spread_z(df_a, df_b, vent_norm)

    out = pd.DataFrame(index=idx)
    out["ret_a"] = np.log(df_a["close"]).diff()
    out["ret_b"] = np.log(df_b["close"]).diff()
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, vent_norm, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    _, _, _, z = _spread_z(df_a, df_b, vent_norm)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto