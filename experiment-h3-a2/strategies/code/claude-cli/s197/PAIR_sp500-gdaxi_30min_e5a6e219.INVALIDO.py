import numpy as np
import pandas as pd

# --- Parámetros libres de la estrategia --------------------------------------------
PARAM_SPACE = {
    "ventana": (20, 200, "int"),          # nº de barras (solo dentro de la ventana horaria) para media/desv del z-score
    "umbral_entrada": (1.0, 3.0, "float"),  # |z| a partir del cual se considera el spread dislocado
    "umbral_salida": (0.1, 1.0, "float"),   # |z| por debajo del cual se considera revertido
    "hold_max": (5, 60, "int"),            # nº máximo de barras dentro de la ventana que se mantiene la posición
}

# --- Ventana horaria de solapamiento europeo-americano (constante de diseño, no optimizable) ---
# Se asume que el índice de los datos viene en UTC (o en una zona homogénea para ambos feeds).
# 13:00-16:00 cubre el rango donde NYSE ya abrió (13:30 UTC en horario de verano / 14:30 en
# horario de invierno) y Xetra todavía no ha cerrado (15:30/16:30 UTC), es decir, el tramo en el
# que AMBAS plazas cotizan simultáneamente casi todo el año.
_VENTANA_INICIO_MIN = 13 * 60
_VENTANA_FIN_MIN = 16 * 60
_TIMEFRAME_MIN = 30  # tamaño de barra de la estrategia


def _minuto_del_dia(index):
    return index.hour * 60 + index.minute


def _en_ventana(index):
    m = _minuto_del_dia(index)
    return (m >= _VENTANA_INICIO_MIN) & (m < _VENTANA_FIN_MIN)


def _cierre_de_ventana(index, en_ventana):
    # Última barra del día que todavía cae dentro de la ventana: la siguiente barra (t + timeframe)
    # ya quedaría fuera. No mira al futuro: se deduce solo de la hora de la barra actual y del
    # tamaño de barra fijo de la estrategia.
    m = _minuto_del_dia(index)
    return en_ventana & ((m + _TIMEFRAME_MIN) >= _VENTANA_FIN_MIN)


def _bars_since(signal_bool, bar_num):
    marcado = bar_num.where(signal_bool)
    relleno = marcado.ffill()
    return bar_num - relleno  # NaN mientras no haya habido ninguna señal previa


def _z_score_en_ventana(spread, en_ventana, ventana):
    # La media y la desviación se calculan SOLO con las barras que caen dentro de la ventana de
    # solapamiento (se ignoran, no se interpolan, las barras fuera de ventana), de modo que el
    # rolling salta directamente de un día al anterior sin contaminarse con horas donde una pata
    # puede estar dormida.
    min_periods = max(5, ventana // 4)
    spread_ventana = spread[en_ventana]
    media_ventana = spread_ventana.rolling(ventana, min_periods=min_periods).mean()
    desv_ventana = spread_ventana.rolling(ventana, min_periods=min_periods).std()

    media = media_ventana.reindex(spread.index)
    desv = desv_ventana.reindex(spread.index)
    desv_valida = desv.where(desv > 1e-12)
    z = (spread - media) / desv_valida
    return media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index
    log_spread = np.log(df_a["close"]) - np.log(df_b["close"])

    en_ventana = _en_ventana(idx)
    cierre_ventana = _cierre_de_ventana(idx, en_ventana)

    media, desv, z = _z_score_en_ventana(log_spread, en_ventana, ventana)

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desviacion"] = desv
    out["z"] = z
    out["en_ventana"] = en_ventana
    out["cierre_ventana"] = cierre_ventana
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index
    log_spread = np.log(df_a["close"]) - np.log(df_b["close"])

    en_ventana = _en_ventana(idx)
    cierre_ventana = _cierre_de_ventana(idx, en_ventana)
    _, _, z = _z_score_en_ventana(log_spread, en_ventana, ventana)
    z = z.fillna(0.0)

    # --- Entradas: dislocación del spread dentro de la ventana de solapamiento -----------------
    entradas_largo = en_ventana & (z < -umbral_entrada)   # spread barato -> largo spread (compra A, vende B)
    entradas_corto = en_ventana & (z > umbral_entrada)    # spread caro   -> corto spread (vende A, compra B)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    bar_num = pd.Series(np.arange(len(idx)), index=idx)
    bsl = _bars_since(entradas_largo, bar_num)  # barras desde la última entrada larga
    bss = _bars_since(entradas_corto, bar_num)  # barras desde la última entrada corta

    # Lado "activo" según cuál de las dos entradas es más reciente (se deduce solo del pasado,
    # sin simular estado); estas dos máscaras son mutuamente excluyentes por construcción.
    lado_largo_activo = bsl.notna() & (bss.isna() | (bsl <= bss))
    lado_corto_activo = bss.notna() & (bsl.isna() | (bss < bsl))

    hold_exit_largo = lado_largo_activo & (bsl >= hold_max)
    hold_exit_corto = lado_corto_activo & (bss >= hold_max)

    reversion = z.abs() < umbral_salida

    salidas_largo = lado_largo_activo & (reversion | cierre_ventana | hold_exit_largo)
    salidas_corto = lado_corto_activo & (reversion | cierre_ventana | hold_exit_corto)

    # Exclusión estricta: ninguna salida puede coincidir con una entrada (de cualquier lado),
    # y entradas_largo/entradas_corto ya son excluyentes entre sí por la propia definición de z.
    salidas_largo = (salidas_largo & ~entradas_largo & ~entradas_corto).fillna(False)
    salidas_corto = (salidas_corto & ~entradas_largo & ~entradas_corto).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto