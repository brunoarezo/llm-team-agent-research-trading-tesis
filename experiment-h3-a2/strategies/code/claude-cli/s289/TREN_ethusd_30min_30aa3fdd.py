import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_rapida": (5, 20, "int"),
    "ema_media": (15, 40, "int"),
    "ema_lenta": (50, 150, "int"),
    "atr_period": (7, 28, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, ema_rapida, ema_media, ema_lenta, atr_period, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema_fast = close.ewm(span=ema_rapida, adjust=False, min_periods=ema_rapida).mean()
    ema_mid = close.ewm(span=ema_media, adjust=False, min_periods=ema_media).mean()
    ema_slow = close.ewm(span=ema_lenta, adjust=False, min_periods=ema_lenta).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_period, adjust=False, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_mid"] = ema_mid
    out["ema_slow"] = ema_slow
    out["atr"] = atr
    return out


def generate_signals(df, ema_rapida, ema_media, ema_lenta, atr_period, atr_mult):
    ind = indicators(df, ema_rapida, ema_media, ema_lenta, atr_period, atr_mult)
    close = df["close"]

    ema_fast = ind["ema_fast"]
    ema_mid = ind["ema_mid"]
    ema_slow = ind["ema_slow"]
    atr = ind["atr"]

    fast_above_mid = ema_fast > ema_mid
    fast_above_mid_prev = fast_above_mid.shift(1)

    cross_up = fast_above_mid & (~fast_above_mid_prev.fillna(False))
    cross_down = (~fast_above_mid) & (fast_above_mid_prev.fillna(False))

    bias_up = close > ema_slow

    entries = (cross_up & bias_up).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_since_entry = np.nan

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    entries_vals = entries.to_numpy()
    cross_down_vals = cross_down.fillna(False).to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if close_vals[i] > highest_since_entry or np.isnan(highest_since_entry):
                highest_since_entry = close_vals[i]

            trailing_stop = highest_since_entry - atr_mult * atr_vals[i]
            stop_hit = (not np.isnan(trailing_stop)) and (close_vals[i] < trailing_stop)

            if cross_down_vals[i] or stop_hit:
                exits_vals[i] = True
                in_position = False
                highest_since_entry = np.nan

        if not in_position and entries_vals[i]:
            in_position = True
            highest_since_entry = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits