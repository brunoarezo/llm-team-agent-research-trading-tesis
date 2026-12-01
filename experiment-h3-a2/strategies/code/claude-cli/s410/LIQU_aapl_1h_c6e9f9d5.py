import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_dia": (0.1, 2.0, "float"),
    "vent_mes": (5, 80, "int"),
    "ratio_tics": (1.0, 3.0, "float"),
    "hold_bars": (1, 6, "int"),
}

# Número fijo de barras horarias de la sesión regular de EE. UU. (9:30-16:00 ~ 7 barras de 1h).
# Es una constante estructural (no un parámetro libre): se usa solo para ubicar la posición
# de cada barra DENTRO de su propia sesión mediante un conteo que avanza hacia adelante
# (cumcount), nunca para mirar cuántas barras quedan por venir.
_BARRAS_POR_SESION = 7


def _bloques_diarios(df, vent_mes):
    """Construye series a nivel de día (una fila por sesión) usando solo información
    ya cerrada de días anteriores, y las devuelve listas para mapear a cada barra
    intradía mediante la fecha de calendario."""
    fecha = df.index.normalize()
    grp = df.groupby(fecha)

    cierre_diario = grp["close"].last()      # cierre de CADA sesión (solo se usa tras shift(1))
    volumen_diario = grp["volume"].sum()     # volumen total de CADA sesión (solo tras shift(1))

    cierre_prev = cierre_diario.shift(1)                       # cierre de la sesión t-1
    ma_contexto = cierre_prev.rolling(vent_mes).mean()         # media de vent_mes cierres previos
    vol_prev_prom = volumen_diario.shift(1).rolling(vent_mes).mean()

    return fecha, grp, cierre_prev, ma_contexto, vol_prev_prom


def indicators(df, umbral_dia, vent_mes, ratio_tics, hold_bars):
    fecha, grp, cierre_prev, ma_contexto, vol_prev_prom = _bloques_diarios(df, vent_mes)

    # Posición dentro de la sesión, contada solo hacia atrás (0 = primera barra del día).
    pos_en_dia = grp.cumcount()
    es_ultima_barra = (pos_en_dia == (_BARRAS_POR_SESION - 1)).astype(float)
    es_penultima_barra = (pos_en_dia == (_BARRAS_POR_SESION - 2)).astype(float)

    # Apertura del día: primer valor del grupo, que por construcción ya ocurrió
    # en o antes de la barra actual (nunca es un dato futuro).
    apertura_dia = grp["open"].transform("first")
    ret_dia = df["close"] / apertura_dia - 1.0

    # Volumen de tics acumulado desde la apertura hasta la barra actual (expanding, causal).
    vol_cum_dia = grp["volume"].cumsum()

    # Mapeo de los agregados diarios (ya cerrados) a cada barra intradía por fecha.
    cierre_prev_bar = fecha.map(cierre_prev)
    ma_contexto_bar = fecha.map(ma_contexto)
    vol_prev_prom_bar = fecha.map(vol_prev_prom)

    out = pd.DataFrame(index=df.index)
    out["ret_dia"] = ret_dia
    out["pos_en_dia"] = pos_en_dia.astype(float)
    out["es_ultima_barra"] = es_ultima_barra
    out["es_penultima_barra"] = es_penultima_barra
    out["vol_cum_dia"] = vol_cum_dia
    out["cierre_prev_bar"] = cierre_prev_bar
    out["ma_contexto_bar"] = ma_contexto_bar
    out["vol_prev_prom_bar"] = vol_prev_prom_bar
    out["cierre_actual"] = df["close"]
    return out


def generate_signals(df, umbral_dia, vent_mes, ratio_tics, hold_bars):
    ind = indicators(df, umbral_dia, vent_mes, ratio_tics, hold_bars)

    es_ultima_barra = ind["es_ultima_barra"] > 0.5
    es_penultima_barra = ind["es_penultima_barra"] > 0.5

    cond_dia_en_contra = ind["ret_dia"] < (-umbral_dia / 100.0)
    cond_contexto_ok = ind["cierre_prev_bar"] > ind["ma_contexto_bar"]
    cond_actividad_no_extrema = ind["vol_cum_dia"] < (ratio_tics * ind["vol_prev_prom_bar"])

    condicion_en_penultima = (
        cond_dia_en_contra & cond_contexto_ok & cond_actividad_no_extrema & es_penultima_barra
    )
    condicion_en_penultima = condicion_en_penultima.fillna(False)

    # La condición se evalúa al cierre de la penúltima barra; la entrada se ejecuta
    # en la apertura de la barra siguiente (la última de la sesión). shift(1) traslada
    # la señal un paso hacia ADELANTE en el tiempo (causal: usa el pasado inmediato
    # para decidir la barra actual, nunca al revés).
    entries = condicion_en_penultima.shift(1).fillna(False) & es_ultima_barra

    # Salida por tiempo: hold_bars barras de sesión después de la entrada.
    exits_por_tiempo = entries.shift(hold_bars).fillna(False)

    # Stop de contexto: solo se puede saber si el cierre diario quedó por debajo de la
    # media una vez que esa sesión terminó (en su última barra). El cierre de "esa
    # misma barra" es información ya materializada (es el propio dato de la barra,
    # no uno futuro). La salida se ejecuta recién en la apertura siguiente, por eso
    # se traslada un paso hacia adelante con shift(1) (no puede ejecutarse en el gap).
    stop_en_ultima_barra = es_ultima_barra & (ind["cierre_actual"] < ind["ma_contexto_bar"])
    stop_en_ultima_barra = stop_en_ultima_barra.fillna(False)
    exits_por_stop = stop_en_ultima_barra.shift(1).fillna(False)

    exits = exits_por_tiempo | exits_por_stop

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits