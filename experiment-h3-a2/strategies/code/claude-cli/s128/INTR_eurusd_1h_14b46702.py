import pandas as pd
import numpy as np
import math

# Hora fija (UTC) de apertura de la sesión europea (Londres). No es un
# parámetro libre porque no se busca optimizar el horario de apertura de
# Londres, sino solo la ventana de solapamiento Londres-Nueva York.
EUROPA_OPEN_HOUR = 7

PARAM_SPACE = {
    "hora_inicio": (10, 16, "int"),        # hora UTC de apertura del solapamiento (idea: 13)
    "duracion_ventana": (2, 5, "int"),     # horas que dura la ventana de solapamiento (idea: 3 -> 13-16 UTC)
    "min_move": (0.1, 1.5, "float"),       # umbral del movimiento europeo previo, en múltiplos de ATR
    "atr_n": (5, 30, "int"),               # nº de barras para el ATR
    "hold_bars": (1, 4, "int"),            # barras máximas en la posición tras la entrada
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _movimiento_europeo(df):
    # Precio de apertura de la barra europea de referencia (07:00 UTC),
    # propagado hacia adelante SOLO dentro del mismo día (ffill es causal:
    # solo copia valores ya conocidos hacia barras futuras).
    hour = df.index.hour
    day_key = df.index.normalize()

    open_europa_raw = df["open"].where(hour == EUROPA_OPEN_HOUR)
    open_europa = open_europa_raw.groupby(day_key).ffill()

    # Movimiento acumulado del tramo europeo usando solo barras ya cerradas:
    # cierre de la barra anterior (shift(1)) frente a la apertura europea.
    movimiento = df["close"].shift(1) - open_europa
    return movimiento, open_europa


def indicators(df, hora_inicio, duracion_ventana, min_move, atr_n, hold_bars):
    atr = _atr(df, atr_n)
    movimiento, open_europa = _movimiento_europeo(df)
    umbral = min_move * atr

    out = pd.DataFrame(index=df.index)
    out["apertura_europa"] = open_europa
    out["movimiento_europeo"] = movimiento
    out["atr"] = atr
    out["umbral"] = umbral
    out["hora"] = df.index.hour
    return out


def generate_signals(df, hora_inicio, duracion_ventana, min_move, atr_n, hold_bars):
    n = len(df)
    ind = indicators(df, hora_inicio, duracion_ventana, min_move, atr_n, hold_bars)

    hour = ind["hora"]
    movimiento = ind["movimiento_europeo"]
    umbral = ind["umbral"]

    valid = movimiento.notna() & umbral.notna()
    entries = (hour == hora_inicio) & valid & (movimiento > umbral)

    exits = pd.Series(False, index=df.index)

    hours_arr = df.index.hour.values
    days_arr = df.index.normalize().values
    entries_pos = np.where(entries.values)[0]

    ventana_fin_hora = hora_inicio + duracion_ventana - 1

    for i in entries_pos:
        dia = days_arr[i]
        j = i
        # Avanza hasta el final de la ventana de solapamiento del mismo día
        while (j + 1 < n) and (days_arr[j + 1] == dia) and (hours_arr[j + 1] <= ventana_fin_hora):
            j += 1
        exit_pos = min(i + hold_bars, j)
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits