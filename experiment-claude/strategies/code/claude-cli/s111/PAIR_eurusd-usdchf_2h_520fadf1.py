import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_pctl_max": (0.70, 0.98, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_pctl_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    desv_rank = desv.rolling(window=250, min_periods=ventana).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_rank"] = desv_rank
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_pctl_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_pctl_max)
    z = ind["z"]
    desv_rank = ind["desv_rank"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    rank_vals = desv_rank.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ri = rank_vals[i]

        if np.isnan(zi):
            continue

        regimen_ok = (not np.isnan(ri)) and (ri < vol_pctl_max)

        if posicion == 0:
            if regimen_ok and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif regimen_ok and zi > z_entrada:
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