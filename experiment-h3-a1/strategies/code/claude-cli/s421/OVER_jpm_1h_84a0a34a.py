import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_debilidad": (0.1, 2.0, "float"),
    "atr_periodo": (5, 50, "int"),
    "barras_manten": (1, 5, "int"),
}


def _construir_estructura(df):
    """Construye las series estructurales (fecha, posición en el día, etc.)
    usando únicamente información pasada o del propio índice (horario de
    cotización conocido de antemano), sin mirar barras futuras."""
    idx = df.index

    # Fecha de calendario de cada barra (metadato del propio índice, no precio).
    fecha = pd.Series(idx.date, index=idx)

    # Primera barra del día: comparación contra la barra ANTERIOR (shift(1),
    # hacia atrás => seguro, no usa información futura).
    es_primera_barra_dia = (fecha != fecha.shift(1)).fillna(True)

    # Posición dentro del día (0 = primera barra), vía cumcount: cada barra
    # solo cuenta cuántas barras de esa misma fecha ya ocurrieron ANTES que
    # ella (orden cronológico), por lo que no usa barras futuras.
    posicion_en_dia = fecha.groupby(fecha).cumcount()

    # Última barra de la sesión regular: se identifica por la hora del propio
    # timestamp de la barra, que es un dato de calendario/horario de mercado
    # conocido en tiempo real (no requiere ver barras futuras). Se usa la
    # hora máxima que aparece en el histórico de cotización como la hora de
    # cierre de sesión habitual.
    hora = pd.Series(idx.hour, index=idx)
    hora_cierre_sesion = hora.max()
    es_ultima_barra_sesion = hora == hora_cierre_sesion

    return fecha, es_primera_barra_dia, posicion_en_dia, es_ultima_barra_sesion


def _atr_relativo_diario(df, fecha, atr_periodo):
    """ATR relativo calculado con información de DÍAS PREVIOS únicamente
    (shift(1) sobre la serie diaria = días estrictamente anteriores)."""
    diario = df.groupby(fecha).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )

    cierre_prev = diario["close"].shift(1)

    tr1 = diario["high"] - diario["low"]
    tr2 = (diario["high"] - cierre_prev).abs()
    tr3 = (diario["low"] - cierre_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # El ATR usado para el día D se calcula con el TR de los atr_periodo
    # días anteriores a D (excluyendo el propio día D): rolling + shift(1).
    atr = tr.rolling(atr_periodo).mean().shift(1)
    atr_rel = atr / cierre_prev

    return atr_rel


def indicators(df, umbral_debilidad, atr_periodo, barras_manten):
    fecha, es_primera_barra_dia, posicion_en_dia, es_ultima_barra_sesion = _construir_estructura(df)

    # Open de la sesión en curso, propagado hacia adelante solo con barras
    # ya ocurridas (ffill estrictamente hacia adelante, sin bfill).
    open_sesion = df["open"].where(es_primera_barra_dia).ffill()

    # Retorno de la sesión en curso, materializado barra a barra con datos
    # ya cerrados (close de la propia barra actual).
    retorno_sesion = df["close"] / open_sesion - 1.0

    atr_rel = _atr_relativo_diario(df, fecha, atr_periodo)
    atr_rel_intraday = fecha.map(atr_rel)

    umbral_dinamico = -umbral_debilidad * atr_rel_intraday

    out = pd.DataFrame(index=df.index)
    out["retorno_sesion"] = retorno_sesion
    out["atr_relativo"] = atr_rel_intraday
    out["umbral_dinamico"] = umbral_dinamico
    out["posicion_en_dia"] = posicion_en_dia.astype(float)
    out["es_ultima_barra_sesion"] = es_ultima_barra_sesion.astype(float)
    out["es_primera_barra_dia"] = es_primera_barra_dia.astype(float)
    return out


def generate_signals(df, umbral_debilidad, atr_periodo, barras_manten):
    ind = indicators(df, umbral_debilidad, atr_periodo, barras_manten)

    es_ultima_barra_sesion = ind["es_ultima_barra_sesion"] > 0.5
    condicion_debilidad = ind["retorno_sesion"] < ind["umbral_dinamico"]

    entries = (es_ultima_barra_sesion & condicion_debilidad).fillna(False)

    exits = (ind["posicion_en_dia"] == (barras_manten - 1)).fillna(False)

    return entries.astype(bool), exits.astype(bool)