import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "percentil_sd": (50, 95, "int"),
}


def indicators(df_a, df_b, lookback, umbral_z, umbral_salida, hold_max, percentil_sd):
    # df_a = audusd, df_b = usdcad
    audusd = df_a["close"].astype(float)
    usdcad = df_b["close"].astype(float)

    cadusd = 1.0 / usdcad

    spread = np.log(audusd) - np.log(cadusd)

    spread_mean = spread.rolling(lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(lookback, min_periods=lookback).std()

    zscore = (spread - spread_mean) / spread_std

    # Filtro de estacionariedad: la std actual debe estar por debajo del
    # percentil p_sd de las std observadas en los ultimos lookback*3 valores.
    ventana_percentil = lookback * 3
    std_threshold = spread_std.rolling(
        ventana_percentil, min_periods=lookback
    ).quantile(percentil_sd / 100.0)

    filtro_ok = spread_std <= std_threshold

    out = pd.DataFrame(
        {
            "cadusd": cadusd,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "std_threshold": std_threshold,
            "filtro_ok": filtro_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, umbral_z, umbral_salida, hold_max, percentil_sd):
    ind = indicators(df_a, df_b, lookback, umbral_z, umbral_salida, hold_max, percentil_sd)

    n = len(ind)
    idx = ind.index

    # Copias explicitas y escribibles (evita arrays de solo lectura
    # heredados de vistas de pandas / copy-on-write).
    z = np.asarray(ind["zscore"].to_numpy(copy=True), dtype=float)
    ok = np.asarray(ind["filtro_ok"].to_numpy(copy=True), dtype=bool)
    ok = np.where(np.isnan(z), False, ok)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            largo_cond = ok[i] and (zi < -umbral_z)
            corto_cond = ok[i] and (zi > umbral_z)
            if largo_cond:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif corto_cond:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = (abs(zi) < umbral_salida) or (barras_en_posicion >= hold_max)
            if posicion == 1 and salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto