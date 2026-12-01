import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_max": (1.0, 8.0, "float"),
    "max_hold_bars": (3, 12, "int"),
    "hora_cierre": (13, 23, "int"),
    "hora_apertura": (0, 13, "int"),
}


def indicators(df, atr_n, rango_max, max_hold_bars, hora_cierre, hora_apertura):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range / ATR causal (usa solo cierres pasados)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.weekday, index=df.index)

    is_open_bar = (hour == hora_apertura)
    is_close_bar = (hour == hora_cierre)

    # Identificador de sesion: se incrementa (de forma causal) cada vez que
    # aparece una barra de apertura de contado. Todo lo que ocurre desde esa
    # barra en adelante (inclusive) pertenece a esa sesion, hasta la
    # siguiente apertura. Esto evita usar fechas de calendario (que podrian
    # partir una sesion nocturna en dos) y no mira nunca hacia adelante:
    # cumsum/cummax/cummin solo usan la barra actual y las anteriores.
    session_id = is_open_bar.astype(int).cumsum()

    session_high = high.groupby(session_id).cummax()
    session_low = low.groupby(session_id).cummin()
    session_range = session_high - session_low

    range_ratio = session_range / atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "session_id": session_id.astype(float),
            "session_range": session_range,
            "range_ratio": range_ratio,
            "hour": hour.astype(float),
            "weekday": weekday.astype(float),
            "is_close_bar": is_close_bar.astype(float),
            "is_open_bar": is_open_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, rango_max, max_hold_bars, hora_cierre, hora_apertura):
    ind = indicators(df, atr_n, rango_max, max_hold_bars, hora_cierre, hora_apertura)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    range_ratio = ind["range_ratio"].to_numpy()
    session_id = ind["session_id"].to_numpy()
    is_close_bar = ind["is_close_bar"].to_numpy()
    is_open_bar = ind["is_open_bar"].to_numpy()
    weekday = ind["weekday"].to_numpy()

    in_position = False
    entry_idx = -1
    hold_count = 0

    for i in range(n):
        if in_position:
            hold_count += 1
            reopened = bool(is_open_bar[i]) and i > entry_idx
            timed_out = hold_count >= max_hold_bars
            if reopened or timed_out:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                hold_count = 0
            continue

        # Solo evaluamos entrada en la barra que cierra la sesion de contado,
        # y solo si ya se observo al menos una apertura previa (session_id>0)
        # para que el rango de sesion este completo y no truncado al inicio
        # de la serie.
        if (
            bool(is_close_bar[i])
            and session_id[i] > 0
            and not np.isnan(range_ratio[i])
            and range_ratio[i] < rango_max
            and weekday[i] != 4  # excluye viernes (tres noches de riesgo)
        ):
            entries.iat[i] = True
            in_position = True
            entry_idx = i
            hold_count = 0

    return entries, exits