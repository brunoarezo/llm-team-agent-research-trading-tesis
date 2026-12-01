import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ref": (4, 10, "int"),        # hora UTC de referencia del inicio de sesión europea
    "hora_entrada": (10, 16, "int"),   # hora UTC de apertura de la ventana de solape (entrada)
    "hora_salida": (14, 20, "int"),    # hora UTC de cierre de la operación
    "ret_min": (0.0, 1.0, "float"),    # umbral mínimo del retorno de sesión, en múltiplos de ATR
    "atr_n": (5, 30, "int"),           # nº de barras para el ATR
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_ref, hora_entrada, hora_salida, ret_min, atr_n):
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.normalize(), index=df.index)

    tr = _true_range(df)
    atr = tr.rolling(int(atr_n), min_periods=int(atr_n)).mean()

    # Cierre en la barra de referencia (hora_ref) de cada día, propagado
    # hacia adelante SOLO dentro del mismo día (nunca hacia atrás -> causal).
    close_at_ref_raw = df["close"].where(hour == hora_ref)
    close_at_ref = close_at_ref_raw.groupby(date).ffill()

    # Cierre de la barra inmediatamente anterior a la actual (siempre pasado).
    prev_close = df["close"].shift(1)

    # Retorno acumulado de la sesión europea ya cerrada, en precio y en ATR.
    ret_session = prev_close - close_at_ref
    atr_prev = atr.shift(1)
    ret_session_atr = ret_session / atr_prev.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "hour": hour,
            "atr": atr,
            "close_at_ref": close_at_ref,
            "ret_session": ret_session,
            "ret_session_atr": ret_session_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_ref, hora_entrada, hora_salida, ret_min, atr_n):
    ind = indicators(df, hora_ref, hora_entrada, hora_salida, ret_min, atr_n)

    hour = ind["hour"]
    ret_session = ind["ret_session"]
    ret_session_atr = ind["ret_session_atr"]

    entry_mask = (
        (hour == hora_entrada)
        & (ret_session > 0)
        & (ret_session_atr > ret_min)
    ).fillna(False)

    entries = pd.Series(entry_mask.to_numpy(), index=df.index)

    n = len(df)
    hours_arr = df.index.hour.to_numpy()
    dates_arr = df.index.normalize().to_numpy()
    positions = np.arange(n)

    hold_bars = int(hora_salida - hora_entrada)
    if hold_bars <= 0:
        hold_bars = 4
    hold_bars = max(1, hold_bars)

    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        day = dates_arr[i]
        candidates = positions[
            (dates_arr == day) & (hours_arr == hora_salida) & (positions > i)
        ]
        if candidates.size > 0:
            exit_pos = int(candidates[0])
        else:
            exit_pos = int(min(i + hold_bars, n - 1))
        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits