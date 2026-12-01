import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "vol_percentil": (50, 95, "int"),
}


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_percentil):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - media) / desv

    ventana_vol = 4 * lookback
    percentil_vol = desv.rolling(window=ventana_vol, min_periods=ventana_vol).quantile(
        vol_percentil / 100.0
    )
    filtro_vol_ok = desv < percentil_vol

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["percentil_vol"] = percentil_vol
    out["filtro_vol_ok"] = filtro_vol_ok

    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_percentil):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_percentil)

    z = ind["z"]
    filtro_vol_ok = ind["filtro_vol_ok"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok_vals = filtro_vol_ok.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z_i = z_vals[i]
        vol_ok_i = vol_ok_vals[i]

        if np.isnan(z_i):
            continue

        if posicion == 0:
            if vol_ok_i and z_i < -z_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vol_ok_i and z_i > z_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(z_i) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(z_i) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto