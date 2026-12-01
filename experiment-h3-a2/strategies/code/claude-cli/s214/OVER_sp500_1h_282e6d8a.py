import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "shock_atr": (0.1, 2.0, "float"),
    "rango_cap": (1.0, 4.0, "float"),
    "hora_cierre": (14, 16, "int"),
    "hora_salida": (10, 13, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, atr_period, shock_atr, rango_cap, hora_cierre, hora_salida):
    atr = _atr(df, atr_period)
    bar_return = df["close"] - df["close"].shift(1)
    bar_range = df["high"] - df["low"]

    hour = df.index.hour
    is_close_bar = pd.Series(hour == hora_cierre, index=df.index)
    is_open_bar = pd.Series(hour == hora_salida, index=df.index)

    ret_atr = bar_return / atr
    range_atr = bar_range / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["bar_range"] = bar_range
    out["ret_atr"] = ret_atr
    out["range_atr"] = range_atr
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, atr_period, shock_atr, rango_cap, hora_cierre, hora_salida):
    ind = indicators(df, atr_period, shock_atr, rango_cap, hora_cierre, hora_salida)

    atr = ind["atr"]
    valid_atr = atr.notna() & (atr > 0)

    is_close_bar = ind["is_close_bar"] > 0.5
    is_open_bar = ind["is_open_bar"] > 0.5

    orderly_close = (ind["ret_atr"] > -shock_atr) & (ind["range_atr"] <= rango_cap)

    entries = is_close_bar & orderly_close & valid_atr
    entries = entries.fillna(False)

    exits = is_open_bar.fillna(False)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits