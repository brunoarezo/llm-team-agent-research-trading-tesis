import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "minutos_antes_cierre": (15, 120, "int"),
    "umbral_retorno_dia": (0.1, 1.5, "float"),
    "vol_window": (10, 100, "int"),
    "tendencia_window": (3, 20, "int"),
}


def _session_bar_index(df):
    """Índice de barra dentro de cada día (0 = primera barra de la sesión)."""
    day = df.index.normalize()
    return day, df.groupby(day).cumcount()


def indicators(df, minutos_antes_cierre, umbral_retorno_dia, vol_window, tendencia_window):
    close = df["close"]
    day, bar_idx = _session_bar_index(df)

    # open de la primera barra del día, propagado hacia adelante (sin mirar al futuro)
    first_open = df["open"].groupby(day).transform("first")

    # retorno del día acumulado hasta la barra actual (cerrada), SOLO con datos pasados
    r_dia = close / first_open - 1.0

    # retorno de 15min barra a barra (sin fuga: usa close actual y close anterior)
    ret_15m = close.pct_change()

    # volatilidad intradía reciente: desvío estándar de los retornos de 15min
    # de las últimas vol_window barras (rolling normal, solo pasado)
    vol_15m = ret_15m.rolling(window=vol_window, min_periods=max(5, vol_window // 2)).std()

    # número de barras transcurridas en el día (>=1 para evitar división por cero)
    n_transcurridas = (bar_idx + 1).astype(float)

    # retorno esperado por volatilidad acumulada hasta la barra actual
    vol_acumulada = vol_15m * np.sqrt(n_transcurridas)
    vol_acumulada = vol_acumulada.replace(0.0, np.nan)

    # retorno del día normalizado por la volatilidad intradía (en "unidades de sigma")
    r_dia_normalizado = r_dia / vol_acumulada

    # media móvil de los closes de las últimas tendencia_window barras (confirma tendencia)
    media_tendencia = close.rolling(window=tendencia_window, min_periods=1).mean()

    # minutos transcurridos desde el inicio de la sesión regular hasta el FIN de la barra actual
    # usado para detectar la ventana de cierre: necesitamos saber cuántas barras quedan hasta
    # el cierre del día. Estimamos el total de barras del día con el máximo visto hasta ahora
    # (no usamos información futura: comparamos solo contra el total de barras YA observadas
    # del día, pero la condición real de entrada se construye en generate_signals usando
    # el número de barras restantes calculado con el conteo final del día anterior como proxy
    # del tamaño de sesión -- ver generate_signals).
    out = pd.DataFrame(index=df.index)
    out["r_dia"] = r_dia
    out["vol_15m"] = vol_15m
    out["r_dia_normalizado"] = r_dia_normalizado
    out["media_tendencia"] = media_tendencia
    out["bar_idx"] = bar_idx
    out["day"] = day
    return out


def generate_signals(df, minutos_antes_cierre, umbral_retorno_dia, vol_window, tendencia_window):
    close = df["close"]
    low = df["low"]
    ind = indicators(df, minutos_antes_cierre, umbral_retorno_dia, vol_window, tendencia_window)

    day = ind["day"]
    bar_idx = ind["bar_idx"]

    # Barras por día: contamos cuántas barras tiene cada día (usando todo el grupo,
    # esto es seguro porque el conteo total de un día solo se conoce con certeza al
    # final de ese día; para no usar información futura dentro del MISMO día,
    # usamos el conteo de barras del día ANTERIOR como estimador del tamaño de sesión,
    # que es información estrictamente pasada).
    bars_per_day_actual = df.groupby(day).size()
    bars_per_day_prev = bars_per_day_actual.shift(1)
    # para el primer día disponible, usamos la moda de los primeros valores conocidos
    bars_per_day_prev = bars_per_day_prev.fillna(bars_per_day_actual.median())
    bars_per_day_map = day.map(bars_per_day_prev)

    # barras de 15 min que representan la ventana de cierre solicitada
    barras_antes_cierre = max(1, int(round(minutos_antes_cierre / 15.0)))

    # la barra "de entrada" es aquella cuyo índice (contando desde 0) es
    # bars_per_day - barras_antes_cierre - 1  (arranca `minutos_antes_cierre` antes del cierre)
    idx_objetivo = (bars_per_day_map - barras_antes_cierre - 1).round()
    es_ventana_entrada = (bar_idx == idx_objetivo)

    # condición 1: retorno del día (normalizado por vol) por encima del umbral
    cond_retorno = ind["r_dia_normalizado"] > umbral_retorno_dia

    # condición 2: close actual por encima de la media de los últimos N closes (no se da vuelta)
    cond_tendencia = close > ind["media_tendencia"]

    entries = (es_ventana_entrada & cond_retorno & cond_tendencia).fillna(False)

    # ---- Salidas ----
    # 1) salida programada: cierre de la última barra de la sesión regular de ese día
    es_ultima_barra_dia = (bar_idx == (bars_per_day_actual.reindex(day.values).values - 1))
    es_ultima_barra_dia = pd.Series(es_ultima_barra_dia, index=df.index).fillna(False)

    # 2) salida anticipada: close cae por debajo del low de la barra de entrada vigente
    #    (stop estructural de una barra). Se propaga el low de la última barra de entrada
    #    activa dentro del mismo día, solo hacia adelante (ffill), reseteando cada día.
    low_en_entrada = low.where(entries)
    low_stop_ref = low_en_entrada.groupby(day).ffill()
    hay_entrada_previa_en_dia = low_stop_ref.notna()
    cond_stop = (close < low_stop_ref) & hay_entrada_previa_en_dia

    exits = (es_ultima_barra_dia | cond_stop).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits