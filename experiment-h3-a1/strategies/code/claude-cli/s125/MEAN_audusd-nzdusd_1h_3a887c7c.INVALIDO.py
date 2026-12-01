import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 100, "int"),
    "vol_max_pct": (50.0, 95.0, "float"),
}


def _nucleo(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    s = np.log(close_a) - np.log(close_b)
    m = s.rolling(window=ventana, min_periods=ventana).mean()

    d = s.diff()
    sigma_d = d.rolling(window=ventana, min_periods=ventana).std() * math.sqrt(ventana)

    z = (s - m) / sigma_d
    z = z.replace([np.inf, -np.inf], np.nan)

    return idx, s, m, sigma_d, z


def indicators(df_a, df_b, ventana, z_entrada, z_stop, hold_max, vol_max_pct):
    idx, s, m, sigma_d, z = _nucleo(df_a, df_b, ventana)

    vol_umbral = sigma_d.rolling(window=500, min_periods=ventana).quantile(vol_max_pct / 100.0)
    regimen_ok = sigma_d <= vol_umbral

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media"] = m
    out["sigma_d"] = sigma_d
    out["z"] = z
    out["vol_umbral"] = vol_umbral
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_stop, hold_max, vol_max_pct):
    idx, s, m, sigma_d, z = _nucleo(df_a, df_b, ventana)

    vol_umbral = sigma_d.rolling(window=500, min_periods=ventana).quantile(vol_max_pct / 100.0)
    regimen_ok = (sigma_d <= vol_umbral).fillna(False)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    ok_vals = regimen_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        ok = ok_vals[i]

        if posicion == 0:
            if ok and zi < -z_entrada:
                posicion = 1
                barras_en_pos = 0
                entradas_largo[i] = True
            elif ok and zi > z_entrada:
                posicion = -1
                barras_en_pos = 0
                entradas_corto[i] = True

        elif posicion == 1:
            barras_en_pos += 1
            salir = (zi >= 0.0) or (zi < -z_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            salir = (zi <= 0.0) or (zi > z_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto