import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "ventana_vol": (5, 60, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _calc(df_a, df_b, ventana_z, ventana_vol, z_entrada, z_salida, hold_max):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    diff = log_ratio.diff()
    vol_diff = diff.rolling(ventana_vol).std()

    media = log_ratio.rolling(ventana_z).mean()
    escala = vol_diff * np.sqrt(ventana_z)
    escala = escala.replace(0.0, np.nan)

    z = (log_ratio - media) / escala

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["diff"] = diff
    out["vol_diff"] = vol_diff
    out["media"] = media
    out["escala"] = escala
    out["z"] = z
    return out


def indicators(df_a, df_b, ventana_z, ventana_vol, z_entrada, z_salida, hold_max):
    return _calc(df_a, df_b, ventana_z, ventana_vol, z_entrada, z_salida, hold_max)


def generate_signals(df_a, df_b, ventana_z, ventana_vol, z_entrada, z_salida, hold_max):
    ind = _calc(df_a, df_b, ventana_z, ventana_vol, z_entrada, z_salida, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            continue

        if posicion == 0:
            if zv <= -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zv >= z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zv >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zv <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto