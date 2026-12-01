import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre_us": (13, 17, "int"),
    "hora_apertura_jp": (0, 3, "int"),
    "gap_ratio": (0.1, 0.9, "float"),
    "hold_bars": (1, 6, "int"),
}


def _sesion_dia(idx, hora_corte):
    """Etiqueta cada timestamp con el 'dia de sesion': cae en el dia
    calendario si su hora es >= hora_corte, si no pertenece al dia calendario
    anterior. Sirve para agrupar barras horarias en sesiones diarias sin
    usar informacion futura (es una funcion puramente local de cada indice)."""
    fecha = idx.normalize()
    hora = idx.hour
    dia_sesion = fecha.where(hora >= hora_corte, fecha - pd.Timedelta(days=1))
    return dia_sesion


def indicators(df_a, df_b, hora_cierre_us, hora_apertura_jp, gap_ratio, hold_bars):
    # df_a = ni225, df_b = sp500
    ni = df_a.copy()
    sp = df_b.copy()

    idx_common = ni.index.union(sp.index)
    ni_c = ni["close"].reindex(idx_common).ffill()
    ni_o = ni["open"].reindex(idx_common)
    sp_c = sp["close"].reindex(idx_common).ffill()

    horas = idx_common.hour

    # --- Retorno nocturno americano ---
    # Barra de cierre de la sesion US: la hora == hora_cierre_us.
    # Su valor "conocido" es el close de esa barra ya cerrada.
    es_cierre_us = pd.Series(horas == hora_cierre_us, index=idx_common)
    cierre_us_val = sp_c.where(es_cierre_us).ffill()
    # Cierre anterior de esa misma serie, 24h (1 dia) antes: el ultimo
    # cierre_us_val conocido, desplazado un "evento" de cierre hacia atras.
    cierre_us_series = cierre_us_val.where(es_cierre_us)
    cierre_us_prev = cierre_us_series.ffill().shift(1).where(es_cierre_us).ffill()
    # retorno_us_noche: valido/actualizado justo en y despues de cada cierre US
    retorno_us_noche = (cierre_us_val / cierre_us_prev - 1.0)

    # --- Deteccion de la apertura de Tokio y el cierre previo de Tokio ---
    es_apertura_jp = pd.Series(horas == hora_apertura_jp, index=idx_common)
    dia_sesion_jp = _sesion_dia(idx_common, hora_apertura_jp)

    ni_open_barra = ni_o.reindex(idx_common)
    ni_close_barra = ni_c.reindex(idx_common)

    df = pd.DataFrame(index=idx_common)
    df["dia_sesion_jp"] = dia_sesion_jp
    df["es_apertura_jp"] = es_apertura_jp.values
    df["ni_open"] = ni_open_barra
    df["ni_close"] = ni_close_barra
    df["retorno_us_noche"] = retorno_us_noche.values

    # Cierre del dia de sesion jp anterior: ultimo close de ni225 registrado
    # en la sesion jp previa (usamos el ultimo close conocido de la sesion
    # anterior, tomado justo antes de que empiece la sesion actual).
    # Marcamos el ultimo close de cada sesion jp usando el propio ffill del
    # cambio de dia_sesion_jp: el valor de ni_close inmediatamente anterior
    # al primer timestamp de la nueva sesion.
    cambio_sesion = df["dia_sesion_jp"] != df["dia_sesion_jp"].shift(1)
    ni_close_prev_sesion = df["ni_close"].shift(1).where(cambio_sesion).ffill()
    df["ni_close_prev_sesion_jp"] = ni_close_prev_sesion

    # Gap de apertura de Tokio, solo definido en la barra de apertura
    gap_apertura_jp = (df["ni_open"] / df["ni_close_prev_sesion_jp"] - 1.0)
    df["gap_apertura_jp"] = gap_apertura_jp.where(df["es_apertura_jp"])

    # Retorno US de la noche relevante: el ultimo conocido en el momento
    # de la apertura de Tokio (ya viene ffill desde el cierre US previo,
    # sin usar nada del futuro).
    df["retorno_us_relevante"] = df["retorno_us_noche"]

    # Umbral de comparacion: gap_ratio * retorno_us_relevante (solo tiene
    # sentido cuando retorno_us_relevante > 0)
    df["umbral_gap"] = gap_ratio * df["retorno_us_relevante"]

    # Reindexamos todo a la union y luego devolvemos alineado con df_a
    df = df.reindex(idx_common)
    df["hold_bars"] = float(hold_bars)

    return df.reindex(df_a.index.union(df_b.index)).loc[idx_common]


def generate_signals(df_a, df_b, hora_cierre_us, hora_apertura_jp, gap_ratio, hold_bars):
    ind = indicators(df_a, df_b, hora_cierre_us, hora_apertura_jp, gap_ratio, hold_bars)

    idx = ind.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    es_apertura_jp = ind["es_apertura_jp"].fillna(False)
    retorno_us = ind["retorno_us_relevante"]
    gap_jp = ind["gap_apertura_jp"]
    umbral_gap = ind["umbral_gap"]

    # Condicion de entrada: en la barra de apertura de Tokio, con
    # retorno US nocturno positivo y gap japones sub-reaccionando
    # (menor que gap_ratio * retorno_us). Todo con datos ya cerrados.
    condicion_entrada = (
        es_apertura_jp
        & (retorno_us > 0)
        & gap_jp.notna()
        & (gap_jp < umbral_gap)
    )

    entradas_largo = condicion_entrada.fillna(False)

    # --- Salidas: hold_bars barras despues de cada entrada, o cierre
    # forzoso al final de la sesion japonesa (cambio de dia_sesion_jp) ---
    dia_sesion = ind["dia_sesion_jp"]
    n = len(idx)
    en_posicion = False
    barras_desde_entrada = 0
    dia_entrada = None

    salida_arr = np.zeros(n, dtype=bool)
    entrada_arr = entradas_largo.values
    dia_arr = dia_sesion.values

    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            fin_por_tiempo = barras_desde_entrada >= hold_bars
            fin_por_sesion = dia_arr[i] != dia_entrada
            if fin_por_tiempo or fin_por_sesion:
                salida_arr[i] = True
                en_posicion = False
                dia_entrada = None
                barras_desde_entrada = 0

        if not en_posicion and entrada_arr[i]:
            en_posicion = True
            barras_desde_entrada = 0
            dia_entrada = dia_arr[i]

    salidas_largo = pd.Series(salida_arr, index=idx)

    # No hay logica de corto en esta estrategia (solo largo el spread
    # ni225 vs sp500 cuando el ni225 sub-reacciona a una noche alcista de EE.UU.)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Garantizar exclusividad total entre las cuatro series
    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo
    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    return (
        entradas_largo.reindex(df_a.index).fillna(False),
        salidas_largo.reindex(df_a.index).fillna(False),
        entradas_corto.reindex(df_a.index).fillna(False),
        salidas_corto.reindex(df_a.index).fillna(False),
    )