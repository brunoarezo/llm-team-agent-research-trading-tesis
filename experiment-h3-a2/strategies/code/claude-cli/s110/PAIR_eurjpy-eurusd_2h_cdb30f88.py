import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "vol_pct": (30.0, 90.0, "float"),
}


def _log_ratio(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    return np.log(close_a) - np.log(close_b)


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, vol_pct):
    r = _log_ratio(df_a, df_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv

    # Percentil de volatilidad realizada usando solo información pasada
    # (rolling quantile sobre ventana de 500 barras, sin mirar al futuro)
    vol_percentil = desv.rolling(window=500, min_periods=ventana).quantile(
        vol_pct / 100.0
    )
    vol_ok = desv < vol_percentil

    out = pd.DataFrame(index=r.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_percentil"] = vol_percentil
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, vol_pct):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, vol_pct)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vol_i = vol_ok_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vol_i and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_i and zi > umbral_z:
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