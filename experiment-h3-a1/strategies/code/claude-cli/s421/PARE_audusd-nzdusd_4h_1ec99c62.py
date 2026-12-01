import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "umbral_z": (0.3, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
}


def _zscore(df_a, df_b, ventana):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0, np.nan)
    # Nunca usar la barra actual sin cerrar: desplazamos una barra.
    z_shift = z.shift(1)
    return spread, media, desv, z_shift


def indicators(df_a, df_b, ventana, umbral_z, hold_bars):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread, media, desv, z = _zscore(df_a, df_b, ventana)

    weekday = pd.Series(idx.weekday, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Identificación de la barra de cierre de semana (viernes, último bloque
    # de 4h de la jornada) y de la barra de reapertura del lunes (primer
    # bloque de 4h de la jornada). Ambas se determinan SOLO con el calendario
    # de la propia barra (día de la semana y hora de cierre), nunca mirando
    # si existe o no una barra siguiente: eso sería información futura.
    es_cierre_viernes = (weekday == 4) & (hour >= 20)
    es_reapertura_lunes = (weekday == 0) & (hour < 4)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["es_cierre_viernes"] = es_cierre_viernes
    out["es_reapertura_lunes"] = es_reapertura_lunes
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_bars):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_bars)
    idx = ind.index
    n = len(idx)

    z = ind["z"]
    ventana_disparo = ind["es_cierre_viernes"] | ind["es_reapertura_lunes"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna()

    # Largo del spread (compra audusd / vende nzdusd) cuando z < -umbral_z
    disparo_largo = ventana_disparo & valido & (z < -umbral_z)
    # Corto del spread (vende audusd / compra nzdusd) cuando z > umbral_z
    disparo_corto = ventana_disparo & valido & (z > umbral_z)

    z_vals = z.to_numpy()
    disparo_largo_vals = disparo_largo.to_numpy()
    disparo_corto_vals = disparo_corto.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        # Gestión de salidas antes de evaluar nuevas entradas en la misma barra
        if en_largo:
            barras_en_pos += 1
            cruzo_cero = (not np.isnan(zi)) and (zi >= 0)
            if cruzo_cero or barras_en_pos >= hold_bars:
                sal_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            cruzo_cero = (not np.isnan(zi)) and (zi <= 0)
            if cruzo_cero or barras_en_pos >= hold_bars:
                sal_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        # Nuevas entradas solo si no hay posición abierta tras la gestión de salida
        if not en_largo and not en_corto:
            if disparo_largo_vals[i]:
                ent_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif disparo_corto_vals[i]:
                ent_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto