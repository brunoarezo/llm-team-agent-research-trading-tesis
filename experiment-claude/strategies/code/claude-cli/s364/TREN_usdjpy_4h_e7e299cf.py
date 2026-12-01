import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_n": (10, 60, "int"),
    "ema_fast": (5, 30, "int"),
    "ema_slow": (20, 100, "int"),
    "slope_n": (5, 30, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, breakout_n, ema_fast, ema_slow, slope_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_f = close.ewm(span=ema_fast, adjust=False).mean()
    ema_s = close.ewm(span=ema_slow, adjust=False).mean()

    ema_s_prev = ema_s.shift(slope_n)
    slow_slope = ema_s - ema_s_prev

    # Máximo de las últimas N barras EXCLUYENDO la barra actual
    rolling_high = high.shift(1).rolling(window=breakout_n, min_periods=breakout_n).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=14, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_f
    out["ema_slow"] = ema_s
    out["slow_slope"] = slow_slope
    out["rolling_high"] = rolling_high
    out["atr"] = atr
    return out


def generate_signals(df, breakout_n, ema_fast, ema_slow, slope_n, atr_mult):
    ind = indicators(df, breakout_n, ema_fast, ema_slow, slope_n, atr_mult)
    close = df["close"]

    breakout = close > ind["rolling_high"]
    ema_order = ind["ema_fast"] > ind["ema_slow"]
    slope_positive = ind["slow_slope"] > 0

    entries = breakout & ema_order & slope_positive
    entries = entries.fillna(False)

    ema_cross_down = ind["ema_fast"] < ind["ema_slow"]

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    max_close_since_entry = np.nan

    close_vals = close.values
    atr_vals = ind["atr"].values
    cross_down_vals = ema_cross_down.fillna(False).values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            if close_vals[i] > max_close_since_entry or np.isnan(max_close_since_entry):
                max_close_since_entry = close_vals[i]

            atr_i = atr_vals[i]
            trailing_stop = max_close_since_entry - atr_mult * atr_i if not np.isnan(atr_i) else -np.inf

            stop_hit = close_vals[i] < trailing_stop
            cross_hit = cross_down_vals[i]

            if stop_hit or cross_hit:
                exits.iloc[i] = True
                in_position = False
                max_close_since_entry = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            max_close_since_entry = close_vals[i]

    return entries, exits