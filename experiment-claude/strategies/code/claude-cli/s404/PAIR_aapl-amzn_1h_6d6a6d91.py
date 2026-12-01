import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_ret": (3, 40, "int"),
    "ventana_z": (30, 250, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 40, "int"),
}


def _spread_zscore(df_a, df_b, ventana_ret, ventana_z):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    cumret_a = ret_a.rolling(ventana_ret).sum()
    cumret_b = ret_b.rolling(ventana_ret).sum()

    spread = cumret_a - cumret_b
    media = spread.rolling(ventana_z).mean()
    desv = spread.rolling(ventana_z).std()

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    return cumret_a, cumret_b, spread, media, desv, zscore


def indicators(df_a, df_b, ventana_ret, ventana_z, z_entrada, z_salida, hold_max):
    cumret_a, cumret_b, spread, media, desv, zscore = _spread_zscore(
        df_a, df_b, ventana_ret, ventana_z
    )

    out = pd.DataFrame(index=df_a.index)
    out["cumret_a"] = cumret_a
    out["cumret_b"] = cumret_b
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana_ret, ventana_z, z_entrada, z_salida, hold_max):
    _, _, _, _, _, zscore = _spread_zscore(df_a, df_b, ventana_ret, ventana_z)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z_vals = zscore.values

    estado = 0  # 0: sin posicion, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            if estado != 0:
                barras_en_pos += 1
            continue

        if estado == 0:
            if z < -z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif z > z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(z) <= z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(z) <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto