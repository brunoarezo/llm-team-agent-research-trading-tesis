import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "min_amp": (0.001, 0.03, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()
    q75 = r.rolling(ventana, min_periods=ventana).quantile(0.75)
    q25 = r.rolling(ventana, min_periods=ventana).quantile(0.25)
    amp = q75 - q25
    z = (r - media) / desv.replace(0, np.nan)
    return r, media, desv, amp, z


def indicators(df_a, df_b, ventana, umbral_z, min_amp, hold_max):
    r, media, desv, amp, z = _spread_stats(df_a, df_b, ventana)
    df = pd.DataFrame(index=df_a.index)
    df["r"] = r
    df["media"] = media
    df["desv"] = desv
    df["amplitud"] = amp
    df["z"] = z
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, min_amp, hold_max):
    r, media, desv, amp, z = _spread_stats(df_a, df_b, ventana)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    amp_vals = amp.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ampi = amp_vals[i]

        if np.isnan(zi) or np.isnan(ampi):
            continue

        if posicion == 0:
            filtro_amplitud = ampi > min_amp
            if filtro_amplitud and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro_amplitud and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruzo_cero = (posicion == 1 and zi >= 0) or (posicion == -1 and zi <= 0)
            tiempo_agotado = barras_en_pos >= hold_max

            if posicion == 1 and (cruzo_cero or tiempo_agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (cruzo_cero or tiempo_agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto