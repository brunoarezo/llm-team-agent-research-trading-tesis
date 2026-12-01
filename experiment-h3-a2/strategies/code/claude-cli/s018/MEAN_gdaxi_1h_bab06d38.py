import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias_ref": (5, 40, "int"),
    "k_contraccion": (0.4, 1.2, "float"),
    "entry_hour": (11, 21, "int"),
    "h_hold": (1, 8, "int"),
    "q_debilidad": (0.1, 0.45, "float"),
}


def indicators(df, n_dias_ref, k_contraccion, entry_hour, h_hold, q_debilidad):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    day = pd.Series(df.index.normalize(), index=df.index)
    bar_range = high - low

    # Rango acumulado del día en curso hasta la barra actual incluida (causal:
    # solo usa barras ya cerradas del propio día).
    rango_dia = bar_range.groupby(day).cumsum()

    # Rango total por día (una fila por día). Solo se usará desplazado un día
    # completo, de modo que al comparar contra la barra de hoy ningún día
    # usado en la mediana está todavía en curso.
    daily_totals = bar_range.groupby(day).sum()
    ref_por_dia = daily_totals.rolling(window=n_dias_ref, min_periods=n_dias_ref).median().shift(1)
    ref = day.map(ref_por_dia)

    close_prev = close.shift(1)
    open_prev = open_.shift(1)
    high_prev = high.shift(1)
    low_prev = low.shift(1)
    day_prev = day.shift(1)
    misma_dia_prev = (day == day_prev).astype(float)

    low2 = np.minimum(low, low_prev)
    high2 = np.maximum(high, high_prev)
    quartile_umbral = low2 + q_debilidad * (high2 - low2)
    breakout_umbral = high2

    contraccion_ratio = rango_dia / ref

    out = pd.DataFrame(index=df.index)
    out["rango_dia"] = rango_dia
    out["ref_mediana"] = ref
    out["contraccion_ratio"] = contraccion_ratio
    out["quartile_umbral"] = quartile_umbral
    out["breakout_umbral"] = breakout_umbral
    out["close_prev"] = close_prev
    out["open_prev"] = open_prev
    out["misma_dia_prev"] = misma_dia_prev
    return out


def generate_signals(df, n_dias_ref, k_contraccion, entry_hour, h_hold, q_debilidad):
    ind = indicators(df, n_dias_ref, k_contraccion, entry_hour, h_hold, q_debilidad)

    close = df["close"]
    open_ = df["open"]
    hour = df.index.hour

    close_prev = ind["close_prev"]
    open_prev = ind["open_prev"]

    es_hora_entrada = pd.Series(hour == entry_hour, index=df.index)
    debilidad_actual = close < open_
    debilidad_prev = close_prev < open_prev
    cond_dos_barras_rojas = debilidad_actual & debilidad_prev
    cond_extremo_bajo = close <= ind["quartile_umbral"]
    cond_contraccion = ind["contraccion_ratio"] < k_contraccion
    cond_misma_dia = ind["misma_dia_prev"] > 0.5

    entries = (
        es_hora_entrada
        & cond_dos_barras_rojas
        & cond_extremo_bajo
        & cond_contraccion
        & cond_misma_dia
    ).fillna(False)

    # Salida por tiempo: en una serie de barras que solo contiene sesión abierta,
    # la barra siguiente a la de entrada es el cierre de hoy, y la que le sigue
    # es la reapertura europea de mañana. Se mantiene h_hold barras de sesión
    # abiertas desde esa reapertura. El desplazamiento es positivo (retraso),
    # por lo que solo usa información ya pasada respecto de la barra de salida.
    desplazamiento = 2 + h_hold
    exits_tiempo = entries.shift(desplazamiento).fillna(False)

    # Salida anticipada: el precio recupera el máximo de las dos barras de
    # entrada. El umbral se fija en cada entrada y se arrastra hacia adelante
    # (ffill, causal) hasta la siguiente entrada.
    umbral_recuperacion = ind["breakout_umbral"].where(entries).ffill()
    exits_breakout = (close > umbral_recuperacion).fillna(False)

    exits = (exits_tiempo | exits_breakout).fillna(False)

    return entries, exits