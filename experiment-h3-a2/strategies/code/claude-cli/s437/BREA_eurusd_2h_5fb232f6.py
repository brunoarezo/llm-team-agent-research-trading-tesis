import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buffer_bps": (0.0, 15.0, "float"),
    "hold_bars": (2, 30, "int"),
    "give_back_bps": (3.0, 30.0, "float"),
}


def _prior_day_high(df):
    # Máximo del día natural, calculado solo con información ya cerrada
    # (shift(1) toma el día anterior completo, nunca el día en curso).
    daily_high = df["high"].groupby(df.index.normalize()).max()
    daily_high_prev = daily_high.shift(1)
    # Propaga el valor del día previo a todas las barras intradía de ese día.
    prev_high = daily_high_prev.reindex(df.index.normalize()).to_numpy()
    return pd.Series(prev_high, index=df.index)


def indicators(df, buffer_bps, hold_bars, give_back_bps):
    prev_high = _prior_day_high(df)
    entry_level = prev_high * (1.0 + buffer_bps / 10000.0)
    stop_level = prev_high * (1.0 - give_back_bps / 10000.0)

    out = pd.DataFrame(index=df.index)
    out["prev_high"] = prev_high
    out["entry_level"] = entry_level
    out["stop_level"] = stop_level
    out["close"] = df["close"]
    out["dist_to_entry_bps"] = (df["close"] - entry_level) / entry_level * 10000.0
    return out


def generate_signals(df, buffer_bps, hold_bars, give_back_bps):
    ind = indicators(df, buffer_bps, hold_bars, give_back_bps)

    close = df["close"]
    entry_level = ind["entry_level"]
    stop_level = ind["stop_level"]

    breakout = (close > entry_level) & entry_level.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if breakout.iat[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            stop_hit = close.iat[i] < stop_level.iat[i] if not pd.isna(stop_level.iat[i]) else False
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits