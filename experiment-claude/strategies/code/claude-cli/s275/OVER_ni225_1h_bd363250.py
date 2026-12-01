import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "umbral_desc": (0.2, 3.0, "float"),
    "hora_cierre": (14, 15, "int"),
}


def indicators(df, sma_n, atr_n, umbral_desc, hora_cierre):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    session_id = df.index.normalize()
    session_open = close.groupby(session_id).transform("first")
    session_return = close - session_open

    hour = df.index.hour
    is_close_bar = hour == hora_cierre
    is_open_bar = pd.Series(False, index=df.index)
    is_open_bar.iloc[1:] = (session_id[1:] != session_id[:-1])
    if len(df.index) > 0:
        is_open_bar.iloc[0] = True

    out = pd.DataFrame(
        {
            "close": close,
            "sma": sma,
            "atr": atr,
            "session_return": session_return,
            "session_open": session_open,
            "is_close_bar": is_close_bar,
            "is_open_bar": is_open_bar,
            "umbral_line": -umbral_desc * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, atr_n, umbral_desc, hora_cierre):
    ind = indicators(df, sma_n, atr_n, umbral_desc, hora_cierre)

    close = ind["close"]
    sma = ind["sma"]
    session_return = ind["session_return"]
    umbral_line = ind["umbral_line"]
    is_close_bar = ind["is_close_bar"]
    is_open_bar = ind["is_open_bar"]

    trend_ok = close > sma
    no_descarga = session_return > umbral_line

    entries = is_close_bar & trend_ok & no_descarga
    entries = entries.fillna(False)

    exits = is_open_bar.copy()
    exits.iloc[0] = False

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits