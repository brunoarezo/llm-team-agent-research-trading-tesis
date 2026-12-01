import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (24, 240, "int"),
    "vol_lookback_mult": (2, 8, "int"),
}


def _spread_stats(df_a, df_b, lookback, vol_lookback_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]
    r = np.log(close_a / close_b)

    media = r.rolling(window=lookback, min_periods=lookback).mean()
    desviacion = r.rolling(window=lookback, min_periods=lookback).std()

    z = (r - media) / desviacion

    vol_window = int(lookback * vol_lookback_mult)
    vol_mediana = desviacion.rolling(window=vol_window, min_periods=vol_window).median()

    return r, media, desviacion, z, vol_mediana


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_lookback_mult):
    r, media, desviacion, z, vol_mediana = _spread_stats(df_a, df_b, lookback, vol_lookback_mult)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["vol_activa"] = desviacion > vol_mediana
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_lookback_mult):
    r, media, desviacion, z, vol_mediana = _spread_stats(df_a, df_b, lookback, vol_lookback_mult)

    vol_activa = desviacion > vol_mediana
    valid = z.notna() & vol_mediana.notna()

    barato = valid & vol_activa & (z < -z_entrada)
    caro = valid & vol_activa & (z > z_entrada)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    barato_vals = barato.to_numpy()
    caro_vals = caro.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            zi_valid = not np.isnan(zi)
            reversion = zi_valid and abs(zi) < z_salida
            tiempo_agotado = barras_en_pos >= hold_max
            if reversion or tiempo_agotado:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            zi_valid = not np.isnan(zi)
            reversion = zi_valid and abs(zi) < z_salida
            tiempo_agotado = barras_en_pos >= hold_max
            if reversion or tiempo_agotado:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto