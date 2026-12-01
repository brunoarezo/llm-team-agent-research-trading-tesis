import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_pctl_max": (0.80, 0.98, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_pctl_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / desv

    # Percentil histórico (causal) de la desviación típica sobre 500 barras
    vol_rank = desv.rolling(window=500, min_periods=ventana).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_pctl_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_pctl_max)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valid = z.notna() & vol_rank.notna()
    filtro_vol = vol_rank < vol_pctl_max

    z_vals = z.values
    valid_vals = valid.values
    filtro_vals = filtro_vol.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if filtro_vals[i] and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro_vals[i] and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto