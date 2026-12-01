import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "ema_n": (20, 100, "int"),
    "atr_n": (7, 28, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, ema_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    ema = close.ewm(span=ema_n, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["ema"] = ema
    out["atr"] = atr
    out["trail_stop_level"] = close - atr_mult * atr
    return out


def generate_signals(df, donchian_n, ema_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    ema = close.ewm(span=ema_n, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False).mean()

    entries = (close > donchian_high) & (close > ema)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = np.nan

    close_vals = close.values
    ema_vals = ema.values
    atr_vals = atr.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]
        if in_position:
            if not np.isnan(c):
                running_max = c if np.isnan(running_max) else max(running_max, c)
            trail_level = running_max - atr_mult * atr_vals[i]
            below_trail = (not np.isnan(trail_level)) and c < trail_level
            below_ema = (not np.isnan(ema_vals[i])) and c < ema_vals[i]
            if below_trail or below_ema:
                exits_vals[i] = True
                in_position = False
                running_max = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                running_max = c

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits