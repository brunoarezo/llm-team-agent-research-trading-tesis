import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_sp": (0.0005, 0.02, "float"),
    "hold_bars": (4, 30, "int"),
    "ventana_ref": (3, 20, "int"),
}


def _nikkei_session_flags(index):
    """
    Devuelve una Serie booleana alineada con `index`, True en la barra que
    corresponde a la última barra de negociación del ni225 de cada día
    (el último timestamp de cada fecha calendario presente en la serie).
    """
    idx = pd.Series(index, index=index)
    dates = idx.index.normalize()
    # la barra es "última del día" si la siguiente barra pertenece a otra fecha
    # (o si es la última barra de toda la serie)
    is_last_of_day = dates != dates.shift(-1)
    # shift(-1) sobre las FECHAS (no sobre valores futuros del activo) solo
    # sirve para etiquetar estructuralmente qué barra es la última de su día,
    # comparación estructural de calendario, no de información de mercado.
    is_last_of_day.iloc[-1] = True
    return is_last_of_day


def indicators(df_a, df_b, umbral_sp, hold_bars, ventana_ref):
    """
    df_a = ni225, df_b = sp500 (por convención de orden de instrumentos:
    ni225, sp500 en la sección Instrumentos).
    Calcula, para cada barra, el retorno acumulado del sp500 desde el cierre
    de la última barra disponible del ni225 (el "cierre embalsado") hasta
    la barra actual, usando únicamente barras ya cerradas.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    common_index = close_a.index.union(close_b.index).sort_values()
    a_al = close_a.reindex(common_index).ffill()
    b_al = close_b.reindex(common_index).ffill()

    # última barra observada del ni225 hasta el momento (información pasada)
    ultimo_cierre_ni225 = close_a.reindex(common_index).ffill()

    # retorno del sp500 desde el momento en que quedó fijado ese último
    # cierre del ni225 (aprox. mediante el valor del sp500 alineado en esa
    # misma barra) hasta la barra actual
    b_en_cierre_ni225 = close_b.reindex(common_index).ffill()
    # nivel del sp500 vigente quedará "congelado" al valor que tenía en la
    # barra en la que el ni225 imprimió su último cierre: para reconstruirlo
    # usamos el propio b_al pero solo tomando su valor en las barras marcadas
    # como "última del día del ni225" y propagándolo hacia delante.
    flags_cierre_jp = _nikkei_session_flags(close_a.index)
    flags_cierre_jp_al = flags_cierre_jp.reindex(common_index).fillna(False)

    nivel_sp_en_cierre_jp = b_al.where(flags_cierre_jp_al).ffill()

    ret_sp_acumulado = (b_al / nivel_sp_en_cierre_jp) - 1.0

    # media móvil corta del retorno acumulado, solo para exponer un
    # estadístico continuo adicional (suaviza ruido de una sola barra,
    # sin mirar al futuro: rolling estándar, no centrado)
    ret_sp_suavizado = ret_sp_acumulado.rolling(ventana_ref, min_periods=1).mean()

    # marcamos si el ni225 está "cerrado" en esta barra (no tiene barra propia)
    ni225_cerrado = ~close_a.index.isin(common_index[common_index.isin(close_a.index)])
    ni225_tiene_barra_propia = pd.Series(common_index.isin(close_a.index), index=common_index)

    # hora_apertura_jp: primera barra de cada día del ni225 (para la salida)
    dates_a = close_a.index.normalize()
    es_apertura_jp = dates_a != pd.Series(dates_a, index=close_a.index).shift(1)
    es_apertura_jp.iloc[0] = True
    es_apertura_jp_al = es_apertura_jp.reindex(common_index).fillna(False)

    out = pd.DataFrame(
        {
            "close_ni225_embalsado": a_al,
            "close_sp500": b_al,
            "nivel_sp_en_cierre_jp": nivel_sp_en_cierre_jp,
            "ret_sp_acumulado": ret_sp_acumulado,
            "ret_sp_suavizado": ret_sp_suavizado,
            "umbral_sp": umbral_sp,
            "ni225_tiene_barra_propia": ni225_tiene_barra_propia,
            "es_apertura_jp": es_apertura_jp_al,
            "es_cierre_jp": flags_cierre_jp_al,
        },
        index=common_index,
    )
    return out


def generate_signals(df_a, df_b, umbral_sp, hold_bars, ventana_ref):
    ind = indicators(df_a, df_b, umbral_sp, hold_bars, ventana_ref)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    ret_sp = ind["ret_sp_acumulado"]
    es_cierre_jp = ind["es_cierre_jp"]
    es_apertura_jp = ind["es_apertura_jp"]
    ni225_tiene_barra = ind["ni225_tiene_barra_propia"]

    # Señal de entrada: solo evaluamos en la barra que sigue inmediatamente
    # al cierre de la sesión japonesa (la primera barra donde el ni225 ya
    # está cerrado tras haber impreso su último cierre), es decir la barra
    # siguiente a "es_cierre_jp". Se dispara cuando el retorno acumulado del
    # sp500 desde ese cierre supera el umbral y el ni225 sigue sin barra
    # propia (mercado cerrado) o es la reapertura misma.
    cierre_jp_prev = es_cierre_jp.shift(1).fillna(False)

    señal_bruta = (ret_sp > umbral_sp) & (~ni225_tiene_barra | cierre_jp_prev)

    # evitar reentradas mientras ya hay posición abierta: se controla con
    # un estado secuencial simple (no vectorizable puro por la regla de
    # "primera barra tras hora_apertura_jp o hold_bars, lo que ocurra antes")
    en_posicion = False
    barras_en_posicion = 0
    entrada_fue_en_barra_cerrada = False

    idx_list = list(idx)
    for i, ts in enumerate(idx_list):
        if not en_posicion:
            if bool(señal_bruta.iloc[i]):
                entradas_largo.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_por_apertura = bool(es_apertura_jp.iloc[i])
            salida_por_tiempo = barras_en_posicion >= hold_bars
            if salida_por_apertura or salida_por_tiempo:
                salidas_largo.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    # Esta estrategia solo opera el lado largo del spread (comprar ni225
    # cuando el sp500 ya subió durante la ventana ciega): no existe
    # simetría razonada para el corto, así que entradas_corto y
    # salidas_corto quedan en False, garantizando exclusión mutua total.
    return entradas_largo, salidas_largo, entradas_corto, salidas_corto