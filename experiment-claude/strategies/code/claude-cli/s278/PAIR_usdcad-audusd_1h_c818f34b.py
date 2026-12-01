import pandas as pd
import numpy as np
import math

# ============================================================
# Estrategia: Reversion del spread usdcad-audusd invertido por
# dislocacion de la pata de materias primas
#
# s = log(usdcad) + log(audusd)
# La suma cancela el dolar comun (usdcad sube con USD fuerte,
# audusd baja con USD fuerte) y deja expuesto el diferencial
# CAD-AUD, dos monedas de materias primas con drivers distintos.
# Se opera reversion a la media de z-score(s) sobre ventana larga,
# filtrando entradas cuando la volatilidad del spread esta en su
# percentil alto reciente (posible ruptura estructural).
# ============================================================

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (20, 300, "int"),
    "pct_vol_max": (0.70, 0.99, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, pct_vol_max):
    # df_a = usdcad, df_b = audusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # spread que cancela el dolar comun y deja CAD-AUD
    spread = log_a + log_b

    media_spread = spread.rolling(ventana, min_periods=ventana).mean()
    desv_spread = spread.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media_spread) / desv_spread

    # ventana larga (3x la ventana principal) para medir si la
    # desviacion actual esta en un percentil historicamente alto
    # (posible ruptura estructural, no reversion normal)
    ventana_larga = ventana * 3
    pct_rank_desv = desv_spread.rolling(
        ventana_larga, min_periods=ventana_larga
    ).rank(pct=True)

    ind = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "media_spread": media_spread,
            "desv_spread": desv_spread,
            "z": z,
            "pct_rank_desv": pct_rank_desv,
        },
        index=df_a.index,
    )
    return ind


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, pct_vol_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, pct_vol_max)

    z = ind["z"]
    pct_rank_desv = ind["pct_rank_desv"]
    z_prev = z.shift(1)
    pct_prev = pct_rank_desv.shift(1)

    valido = z.notna() & z_prev.notna() & pct_prev.notna()

    # filtro estructural: no entrar si la volatilidad reciente del
    # spread esta por encima del percentil pct_vol_max (evita el
    # anclaje a una media no estacionaria durante una ruptura)
    filtro_estructural = pct_prev < pct_vol_max

    # cruces de z respecto a la barra cerrada anterior
    cruza_abajo_entrada = (z_prev >= -z_entrada) & (z < -z_entrada)
    cruza_arriba_entrada = (z_prev <= z_entrada) & (z > z_entrada)
    cruza_arriba_salida_largo = (z_prev <= -z_salida) & (z > -z_salida)
    cruza_abajo_salida_corto = (z_prev >= z_salida) & (z < z_salida)

    cand_entrada_largo = (valido & filtro_estructural & cruza_abajo_entrada).to_numpy()
    cand_entrada_corto = (valido & filtro_estructural & cruza_arriba_entrada).to_numpy()
    cand_salida_largo = (valido & cruza_arriba_salida_largo).to_numpy()
    cand_salida_corto = (valido & cruza_abajo_salida_corto).to_numpy()

    n = len(ind)
    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    # maquina de estados: solo una posicion de spread abierta a la vez.
    # se necesita para el decaimiento temporal (hold_max), que depende
    # de cuantas barras lleva abierta la posicion actual; solo se usa
    # informacion de la barra i y anteriores (sin adelanto).
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 0:
            if cand_entrada_largo[i]:
                posicion = 1
                barras_en_posicion = 0
                out_entradas_largo[i] = True
            elif cand_entrada_corto[i]:
                posicion = -1
                barras_en_posicion = 0
                out_entradas_corto[i] = True
        elif posicion == 1:
            barras_en_posicion += 1
            if cand_salida_largo[i] or barras_en_posicion >= hold_max:
                out_salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if cand_salida_corto[i] or barras_en_posicion >= hold_max:
                out_salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    idx = ind.index
    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto