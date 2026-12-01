import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),        # ventana para media/desv. del spread (barras de 2h)
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada en z-score
    "z_out": (0.0, 1.5, "float"),   # umbral de salida (retorno a la media)
    "hold_max": (5, 100, "int"),    # barras máximas en posición antes de forzar salida
    "vol_min_pct": (0.0, 0.5, "float"),  # percentil móvil mínimo de volatilidad del spread para operar
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max, vol_min_pct):
    # df_a = eurjpy, df_b = audjpy (alineadas por timestamp, barras cerradas)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b

    # Media y desviación del spread calculadas SOLO con barras pasadas:
    # se desplaza una barra antes de aplicar la ventana móvil.
    mean_s = spread.shift(1).rolling(n_z, min_periods=n_z).mean()
    std_s = spread.shift(1).rolling(n_z, min_periods=n_z).std()

    z = (spread - mean_s) / std_s

    # Filtro de volatilidad: la desv. típica actual del spread debe superar
    # su propio percentil móvil (vol_min_pct), evitando compresiones.
    vol_lookback = max(int(n_z * 3), n_z + 1)
    vol_threshold = std_s.rolling(vol_lookback, min_periods=vol_lookback).quantile(vol_min_pct)
    vol_ok = std_s >= vol_threshold

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean_s": mean_s,
            "std_s": std_s,
            "z": z,
            "vol_threshold": vol_threshold,
            "vol_ok": vol_ok.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max, vol_min_pct):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max, vol_min_pct)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(0.0) > 0.5

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    vol_vals = vol_ok.values

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if math.isnan(zi):
            continue

        if position == 0:
            if vi and zi < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and zi > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto