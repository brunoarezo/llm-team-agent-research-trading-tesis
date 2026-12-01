import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversion del spread SP500/NDX solo en la ventana de cierre de cash americano
# ---------------------------------------------------------------------------
# Tesis: el desvio del residuo log(ndx)-log(sp500) solo revierte de forma
# fiable cuando hay agentes obligados a cerrarlo (arbitraje de cesta de ETF,
# market-on-close, cobertura delta de opciones sobre indice que usan el
# subyacente liquido). Eso ocurre en la sesion de efectivo de EE.UU.
# Fuera de esa ventana el desvio es ruido de cotizacion de CFD y no se opera.

PARAM_SPACE = {
    "ventana": (10, 100, "int"),          # ventana de media/desv del residuo
    "umbral_entrada": (1.0, 3.0, "float"),  # |z| minimo para abrir spread
    "umbral_salida": (0.0, 1.5, "float"),   # |z| maximo para cerrar spread
    "hold_max": (5, 30, "int"),             # barras maximas en posicion
}

# Sesion de efectivo americano en UTC (aprox. 14:30-21:00 UTC).
_SESION_INICIO_MIN = 14 * 60 + 30
_SESION_FIN_MIN = 21 * 60 + 0


def _sesion_efectivo_us(index):
    minutos = index.hour * 60 + index.minute
    return (minutos >= _SESION_INICIO_MIN) & (minutos < _SESION_FIN_MIN)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # df_a = ndx, df_b = sp500
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    residuo = log_a - log_b
    media_residuo = residuo.rolling(window=ventana, min_periods=ventana).mean()
    desv_residuo = residuo.rolling(window=ventana, min_periods=ventana).std()
    z = (residuo - media_residuo) / desv_residuo

    in_session = pd.Series(_sesion_efectivo_us(df_a.index), index=df_a.index)

    cruce_largo_bruto = z < -umbral_entrada
    cruce_corto_bruto = z > umbral_entrada
    salida_umbral = z.abs() < umbral_salida

    out = pd.DataFrame(
        {
            "residuo": residuo,
            "media_residuo": media_residuo,
            "desv_residuo": desv_residuo,
            "z": z,
            "in_session": in_session,
            "cruce_largo_bruto": cruce_largo_bruto,
            "cruce_corto_bruto": cruce_corto_bruto,
            "salida_umbral": salida_umbral,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)

    in_session = ind["in_session"]
    cruce_largo = ind["cruce_largo_bruto"]
    cruce_corto = ind["cruce_corto_bruto"]
    cruce_largo_prev = cruce_largo.shift(1).fillna(False)
    cruce_corto_prev = cruce_corto.shift(1).fillna(False)

    # Entrada solo en el cruce del umbral (no reentrar en un desvio persistente)
    # y solo dentro de la sesion de efectivo de EE.UU.
    entrada_larga_bruta = cruce_largo & (~cruce_largo_prev) & in_session
    entrada_corta_bruta = cruce_corto & (~cruce_corto_prev) & in_session

    salida_umbral = ind["salida_umbral"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entrada_larga_arr = entrada_larga_bruta.to_numpy()
    entrada_corta_arr = entrada_corta_bruta.to_numpy()
    salida_umbral_arr = salida_umbral.to_numpy()
    in_session_arr = in_session.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        exited = False

        if position == 1:
            bars_in_pos += 1
            if (
                salida_umbral_arr[i]
                or (not in_session_arr[i])
                or bars_in_pos >= hold_max
            ):
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
                exited = True
        elif position == -1:
            bars_in_pos += 1
            if (
                salida_umbral_arr[i]
                or (not in_session_arr[i])
                or bars_in_pos >= hold_max
            ):
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0
                exited = True

        if position == 0 and not exited:
            if entrada_larga_arr[i]:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif entrada_corta_arr[i]:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto