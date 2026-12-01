import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (0, 9, "int"),      # hora (server time) de arranque de la sesión de referencia
    "hora_entrada": (12, 20, "int"),   # hora de la barra de entrada, ventana previa a la fijación PM de Londres
    "atr_n": (5, 30, "int"),           # periodo del ATR horario
    "umbral_atr": (0.1, 2.0, "float"), # múltiplo de ATR exigido a la caída acumulada de sesión
    "hold_bars": (1, 8, "int"),        # barras de permanencia máxima tras la entrada
}


def _true_range(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_inicio, hora_entrada, atr_n, umbral_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    hour = pd.Series(df.index.hour, index=df.index)
    date = df.index.normalize()

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    # ATR ya cerrado en la barra inmediatamente anterior a la actual.
    atr_prev = atr.shift(1)

    # Cierre de la barra de hora_inicio, propagado hacia adelante dentro del
    # mismo día (solo usa información ya conocida: ffill nunca mira al futuro).
    start_marker = close.where(hour == hora_inicio)
    start_close_ffill = start_marker.groupby(date).ffill()
    prev_start_close = start_close_ffill.shift(1)
    prev_close = close.shift(1)

    # Retorno acumulado (en precio) de la sesión, medido entre la barra de
    # hora_inicio y la barra inmediatamente anterior a la actual, ambas ya
    # cerradas en el momento de decidir.
    session_move = prev_close - prev_start_close

    # Umbral: caída mínima exigida, expresada en unidades de ATR (siempre
    # negativo porque umbral_atr y atr_prev son positivos).
    threshold = -umbral_atr * atr_prev

    # Máximo de la sesión entre hora_inicio (incluida) y hora_entrada
    # (excluida); una vez pasada hora_entrada este valor queda fijo el resto
    # del día (cummax/ffill agrupados por fecha, sin fuga de información).
    window_mask = (hour >= hora_inicio) & (hour < hora_entrada)
    high_in_window = high.where(window_mask)
    session_max_at_entry = high_in_window.groupby(date).cummax().groupby(date).ffill()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["session_start_close"] = start_close_ffill
    out["session_move"] = session_move
    out["threshold"] = threshold
    out["session_max_at_entry"] = session_max_at_entry
    return out


def generate_signals(df, hora_inicio, hora_entrada, atr_n, umbral_atr, hold_bars):
    ind = indicators(df, hora_inicio, hora_entrada, atr_n, umbral_atr, hold_bars)
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)

    is_entry_hour = hour == hora_entrada
    valid = ind["session_move"].notna() & ind["threshold"].notna()

    # Única condición (sin redundancia contradictoria): la caída acumulada
    # de sesión debe superar, en magnitud, umbral_atr veces el ATR. Como el
    # umbral es siempre negativo, esto ya implica session_move < 0.
    entries = is_entry_hour & valid & (ind["session_move"] < ind["threshold"])
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de la entrada.
    exit_time = entries.shift(hold_bars, fill_value=False)

    # Mientras la operación sigue abierta (desde la barra de entrada hasta
    # justo antes de la salida por tiempo), salir antes si el cierre supera
    # el máximo de sesión previo a la entrada.
    in_position = entries.rolling(window=hold_bars, min_periods=1).max().astype(bool)
    session_max = ind["session_max_at_entry"]
    exit_price = in_position & session_max.notna() & (close > session_max)

    exits = (exit_time | exit_price).fillna(False).astype(bool)

    return entries, exits