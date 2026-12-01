import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "ventana_corta": (5, 40, "int"),
    "ventana_larga": (60, 300, "int"),
}


def _spread_stats(df_a, df_b, ventana_z, ventana_corta, ventana_larga):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    s = s.reindex(df_a.index.union(df_b.index)).sort_index()
    s = s.loc[df_a.index.intersection(df_b.index)]
    s = s.dropna()

    media = s.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desvio = s.rolling(window=ventana_z, min_periods=ventana_z).std()
    z = (s - media) / desvio

    # filtro de régimen: volatilidad reciente de las diferencias del spread
    # respecto a la volatilidad de largo plazo (solo pasado, sin centrar)
    diffs = s.diff()
    vol_corta = diffs.rolling(window=ventana_corta, min_periods=ventana_corta).std()
    vol_larga = diffs.rolling(window=ventana_larga, min_periods=ventana_larga).std()
    ratio_regimen = vol_corta / vol_larga

    return s, media, desvio, z, ratio_regimen


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, ventana_corta, ventana_larga):
    s, media, desvio, z, ratio_regimen = _spread_stats(
        df_a, df_b, ventana_z, ventana_corta, ventana_larga
    )

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desvio_spread"] = desvio
    out["z_score"] = z
    out["ratio_regimen"] = ratio_regimen
    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, ventana_corta, ventana_larga):
    ratio_max = 2.0
    stop_z = 4.0
    hold_max = 200  # barras máximas en posición, coherente con 1h y regímenes de reversión

    s, media, desvio, z, ratio_regimen = _spread_stats(
        df_a, df_b, ventana_z, ventana_corta, ventana_larga
    )

    desvio_valida = desvio > 0
    regimen_ok = ratio_regimen <= ratio_max

    z_prev = z.shift(1)

    condiciones_base = desvio_valida & regimen_ok & z.notna() & z_prev.notna()

    cruce_abajo = (z_prev >= -z_entrada) & (z < -z_entrada)
    cruce_arriba = (z_prev <= z_entrada) & (z > z_entrada)

    entradas_largo_raw = cruce_abajo & condiciones_base
    entradas_corto_raw = cruce_arriba & condiciones_base

    # exclusividad ya garantizada: -z_entrada != +z_entrada, ambas condiciones
    # no pueden ser verdaderas a la vez salvo z_entrada <= 0, que el rango excluye

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    entradas_largo_vals = entradas_largo_raw.values
    entradas_corto_vals = entradas_corto_raw.values

    sal_largo_vals = np.zeros(n, dtype=bool)
    sal_corto_vals = np.zeros(n, dtype=bool)
    ent_largo_vals = np.zeros(n, dtype=bool)
    ent_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if en_posicion != 0:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi):
                if abs(zi) <= z_salida:
                    salir = True
                elif abs(zi) >= stop_z:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if en_posicion == 1:
                    sal_largo_vals[i] = True
                else:
                    sal_corto_vals[i] = True
                en_posicion = 0
                barras_en_pos = 0
                continue

        if en_posicion == 0:
            if entradas_largo_vals[i]:
                ent_largo_vals[i] = True
                en_posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                ent_corto_vals[i] = True
                en_posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo_vals, index=z.index)
    entradas_corto = pd.Series(ent_corto_vals, index=z.index)
    salidas_largo = pd.Series(sal_largo_vals, index=z.index)
    salidas_corto = pd.Series(sal_corto_vals, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto