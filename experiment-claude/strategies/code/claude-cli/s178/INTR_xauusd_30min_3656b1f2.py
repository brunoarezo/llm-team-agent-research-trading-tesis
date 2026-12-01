import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12.0, 17.0, "float"),
    "n_barras_previas": (2, 12, "int"),
    "umbral_ret": (0.2, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
    "atr_periodo": (5, 30, "int"),
}


def _hora_a_hora_minuto(hora_entrada):
    # hora_entrada codifica hora:minuto en formato fraccionario, donde la
    # parte decimal >= .25 se interpreta como media hora (barras de 30min).
    hora = int(math.floor(hora_entrada))
    frac = hora_entrada - hora
    minuto = 30 if frac >= 0.25 else 0
    return hora, minuto


def _true_range(df):
    high = df["high"]
    low = df["low"]
    close_prev = df["close"].shift(1)
    rango1 = high - low
    rango2 = (high - close_prev).abs()
    rango3 = (low - close_prev).abs()
    tr = pd.concat([rango1, rango2, rango3], axis=1).max(axis=1)
    return tr


def indicators(df, hora_entrada, n_barras_previas, umbral_ret, hold_bars, atr_periodo):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ATR de 30min, causal: la barra t solo usa datos hasta t.
    tr = _true_range(df)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    # Todo lo usado para decidir en la barra t debe corresponder a barras
    # ya cerradas antes de t, por eso se desplaza una posicion (shift(1)).
    atr_prev = atr.shift(1)

    close_prev = close.shift(1)
    close_prev_n = close.shift(1 + n_barras_previas)
    cum_change_prev = close_prev - close_prev_n  # retroceso acumulado en precio

    midpoint_prev = (high.shift(1) + low.shift(1)) / 2.0

    threshold = umbral_ret * atr_prev

    hora, minuto = _hora_a_hora_minuto(hora_entrada)
    hour_match = ((df.index.hour == hora) & (df.index.minute == minuto)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["cum_change_prev"] = cum_change_prev
    out["threshold"] = threshold
    out["close_prev"] = close_prev
    out["midpoint_prev"] = midpoint_prev
    out["hour_match"] = hour_match
    return out


def generate_signals(df, hora_entrada, n_barras_previas, umbral_ret, hold_bars, atr_periodo):
    ind = indicators(
        df,
        hora_entrada=hora_entrada,
        n_barras_previas=n_barras_previas,
        umbral_ret=umbral_ret,
        hold_bars=hold_bars,
        atr_periodo=atr_periodo,
    )

    condicion_hora = ind["hour_match"] > 0.5
    condicion_retroceso = ind["cum_change_prev"] <= -ind["threshold"]
    condicion_por_debajo_medio = ind["close_prev"] < ind["midpoint_prev"]

    entries = condicion_hora & condicion_retroceso & condicion_por_debajo_medio
    entries = entries.fillna(False)

    # Salida por tiempo: hold_bars barras despues de cada entrada. Usar un
    # shift positivo (hacia adelante) es causal: la salida en t solo mira
    # si hubo una entrada en t - hold_bars, informacion ya conocida.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits