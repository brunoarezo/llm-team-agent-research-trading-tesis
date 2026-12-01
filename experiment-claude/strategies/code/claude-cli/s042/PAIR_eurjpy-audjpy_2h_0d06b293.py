import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_lookback": (30, 300, "int"),
    "max_bars": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_lookback, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    vol_actual = desv
    vol_mediana = desv.rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_activa = vol_actual > vol_mediana

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["vol_activa"] = vol_activa

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_lookback, max_bars):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_lookback, max_bars)
    z = ind["z"]
    vol_activa = ind["vol_activa"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_activa.to_numpy()

    posicion = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                bars_en_pos = 0
            elif vi and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                bars_en_pos = 0
        elif posicion == 1:
            bars_en_pos += 1
            if abs(zi) < umbral_salida or bars_en_pos >= max_bars:
                salidas_largo.iloc[i] = True
                posicion = 0
                bars_en_pos = 0
        elif posicion == -1:
            bars_en_pos += 1
            if abs(zi) < umbral_salida or bars_en_pos >= max_bars:
                salidas_corto.iloc[i] = True
                posicion = 0
                bars_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto