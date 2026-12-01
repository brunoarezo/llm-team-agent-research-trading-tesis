import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.2, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    idx = log_a.index.intersection(log_b.index)
    log_a = log_a.loc[idx]
    log_b = log_b.loc[idx]

    base_a = log_a.iloc[0]
    base_b = log_b.iloc[0]
    norm_a = log_a - base_a
    norm_b = log_b - base_b

    spread = norm_a - norm_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_z_salida, hold_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=z.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_z_salida, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    umbral_confirmacion = umbral_z * 0.5

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = z_prev_vals[i]

        if np.isnan(zi) or np.isnan(zpi):
            continue

        if posicion == 0:
            spread_barato = (zi < -umbral_z) and (zpi < -umbral_confirmacion)
            spread_caro = (zi > umbral_z) and (zpi > umbral_confirmacion)

            if spread_barato and not spread_caro:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif spread_caro and not spread_barato:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) < umbral_z_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto