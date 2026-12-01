import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_norm": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _spread_z(df_a, df_b, vent_norm):
    log_a = np.log(df_a["close"])
    log_b_inv = -np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b_inv.diff()

    cum_ret_a = ret_a.rolling(window=vent_norm, min_periods=vent_norm).sum()
    cum_ret_b = ret_b.rolling(window=vent_norm, min_periods=vent_norm).sum()

    spread = (cum_ret_a - cum_ret_b).reindex(df_a.index)

    media = spread.rolling(window=vent_norm, min_periods=vent_norm).mean()
    desv = spread.rolling(window=vent_norm, min_periods=vent_norm).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, vent_norm, z_entrada, z_salida, hold_max):
    spread, media, desv, z = _spread_z(df_a, df_b, vent_norm)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_vent"] = media
    out["desv_vent"] = desv
    out["z"] = z
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, vent_norm, z_entrada, z_salida, hold_max):
    _, _, _, z = _spread_z(df_a, df_b, vent_norm)

    n = len(z)
    idx = z.index
    z_vals = z.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) < z_salida or barras_en_pos >= hold_max:
                    salidas_largo[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) < z_salida or barras_en_pos >= hold_max:
                    salidas_corto[i] = True
                    posicion = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto