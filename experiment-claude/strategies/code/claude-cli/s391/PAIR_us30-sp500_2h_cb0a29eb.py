import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 150, "int"),
    "umbral_entrada": (2.0, 4.0, "float"),
    "umbral_salida": (0.2, 1.0, "float"),
    "hold_max": (8, 60, "int"),
    "vol_pctl_max": (0.70, 0.98, "float"),
}


def _compute_z(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv.replace(0.0, np.nan)

    # Percentil de la desviación actual dentro de los últimos 250 valores
    # (usando solo información pasada y presente, sin mirar al futuro).
    vol_pctl = desv.rolling(window=250, min_periods=ventana).rank(pct=True)

    return log_ratio, media, desv, z, vol_pctl, idx


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_pctl_max):
    log_ratio, media, desv, z, vol_pctl, idx = _compute_z(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_pctl"] = vol_pctl
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_pctl_max):
    log_ratio, media, desv, z, vol_pctl, idx = _compute_z(df_a, df_b, ventana)

    n = len(idx)
    z_vals = z.to_numpy()
    vol_vals = vol_pctl.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Estado: 0 = sin posicion, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            estado = 0
            barras_en_pos = 0
            continue

        vol_ok = (not np.isnan(vi)) and (vi < vol_pctl_max)

        if estado == 0:
            if vol_ok and zi <= -umbral_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif vol_ok and zi >= umbral_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto