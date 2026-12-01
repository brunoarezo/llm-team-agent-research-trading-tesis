import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_debil": (0.05, 0.6, "float"),      # umbral de debilidad del cierre dentro del rango diario
    "n_tendencia": (20, 120, "int"),       # ventana de la media de tendencia (en barras de 1h)
    "n_manten": (1, 8, "int"),             # barras mantenidas desde la entrada (1 = cruza el hueco nocturno)
    "k_stop": (0.5, 4.0, "float"),         # múltiplo de ATR para el stop de protección
}


def _dia_info(df):
    """Construye, de forma causal (sin mirar al futuro), el día calendario de cada
    barra y el rango (high/low) acumulado SOLO con barras ya cerradas de ese día."""
    dia = df.index.normalize()
    dia_ser = pd.Series(dia, index=df.index)

    # rango del día usando únicamente barras ya cerradas del propio día (expanding, causal)
    day_high_sofar = df["high"].groupby(dia_ser).cummax()
    day_low_sofar = df["low"].groupby(dia_ser).cummin()

    # hora de cada barra (dato de la propia barra, no del futuro)
    horas = df.index.hour

    # hora máxima alcanzada CADA día (se calculará por día completo, pero solo se usa
    # desplazada hacia días anteriores -> nunca se usa el día actual ni el futuro)
    horas_por_dia = pd.Series(horas, index=df.index)
    max_hora_dia = horas_por_dia.groupby(dia_ser).max()  # una entrada por día calendario
    # desplazamos en el EJE DE DIAS (shift positivo = pasado): la hora de cierre
    # "esperada" para hoy es la que tuvo el ULTIMO día anterior con datos
    hora_cierre_esperada_por_dia = max_hora_dia.shift(1)
    hora_cierre_esperada = dia_ser.map(hora_cierre_esperada_por_dia)

    # una barra es "cierre de sesión" si su hora alcanza (o supera) la hora de cierre
    # esperada, estimada exclusivamente con información de días ANTERIORES (causal).
    es_cierre_sesion = (horas >= hora_cierre_esperada.values) & hora_cierre_esperada.notna().values

    return dia_ser, day_high_sofar, day_low_sofar, pd.Series(es_cierre_sesion, index=df.index)


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=14, min_periods=14).mean()


def indicators(df, k_debil, n_tendencia, n_manten, k_stop):
    dia_ser, day_high_sofar, day_low_sofar, es_cierre_sesion = _dia_info(df)

    rango = day_high_sofar - day_low_sofar
    pos_cierre = (df["close"] - day_low_sofar) / rango.replace(0.0, np.nan)

    # cierre previo: el ultimo "cierre de sesion" ESTRICTAMENTE anterior a la barra actual
    cierre_en_eod = df["close"].where(es_cierre_sesion)
    cierre_previo_eod = cierre_en_eod.shift(1).ffill()
    retorno_dia = df["close"] / cierre_previo_eod - 1.0

    sma_trend = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    atr14 = _atr14(df)

    out = pd.DataFrame(index=df.index)
    out["es_cierre_sesion"] = es_cierre_sesion.astype(float)
    out["pos_cierre"] = pos_cierre
    out["retorno_dia"] = retorno_dia
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["day_high_sofar"] = day_high_sofar
    out["day_low_sofar"] = day_low_sofar
    return out


def generate_signals(df, k_debil, n_tendencia, n_manten, k_stop):
    ind = indicators(df, k_debil, n_tendencia, n_manten, k_stop)

    es_cierre_sesion = ind["es_cierre_sesion"] > 0.5
    pos_cierre = ind["pos_cierre"]
    retorno_dia = ind["retorno_dia"]
    sma_trend = ind["sma_trend"]
    atr14 = ind["atr14"]
    day_low_sofar = ind["day_low_sofar"]

    condicion_debilidad = pos_cierre <= k_debil
    condicion_retorno = retorno_dia <= 0.0
    condicion_tendencia = df["close"] > sma_trend

    entries = (
        es_cierre_sesion
        & condicion_debilidad
        & condicion_retorno
        & condicion_tendencia
    ).fillna(False)

    # salida temporal: n_manten barras despues de la entrada (shift positivo = pasado,
    # no se usa informacion futura; exits[i] depende de entries[i - n_manten])
    salida_temporal = entries.shift(n_manten).fillna(False)

    # nivel de stop: construido con el low del dia de ENTRADA (que coincide con el
    # low completo del dia porque la entrada ocurre en el cierre de sesion) y el ATR
    # vigente en ese mismo instante; se propaga hacia adelante solo con datos pasados (ffill)
    low_dia_entrada = day_low_sofar.where(entries).ffill()
    atr_entrada = atr14.where(entries).ffill()
    nivel_stop = low_dia_entrada - k_stop * atr_entrada

    salida_stop = (df["close"] < nivel_stop).fillna(False)

    exits = (salida_temporal | salida_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits