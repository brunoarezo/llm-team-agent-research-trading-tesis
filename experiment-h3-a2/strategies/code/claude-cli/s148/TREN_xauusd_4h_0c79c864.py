import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "ma_n": (10, 60, "int"),
    "slope_n": (3, 20, "int"),
    "atr_n": (7, 28, "int"),
    "trail_atr": (2.0, 6.0, "float"),
}


def indicators(df, don_n, ma_n, slope_n, atr_n, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(don_n).max().shift(1)

    ma = close.rolling(ma_n).mean()
    ma_slope = ma - ma.shift(slope_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["ma"] = ma
    out["ma_slope"] = ma_slope
    out["atr"] = atr
    return out


def generate_signals(df, don_n, ma_n, slope_n, atr_n, trail_atr):
    ind = indicators(df, don_n, ma_n, slope_n, atr_n, trail_atr)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    regime_up = ind["ma_slope"] > 0

    raw_entry = (breakout & regime_up).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    max_close_since_entry = -np.inf

    atr_vals = ind["atr"]

    for i in range(len(df)):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                max_close_since_entry = close.iloc[i]
        else:
            max_close_since_entry = max(max_close_since_entry, close.iloc[i])
            atr_i = atr_vals.iloc[i]
            if pd.isna(atr_i):
                continue
            trail_stop = max_close_since_entry - trail_atr * atr_i
            if close.iloc[i] < trail_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                max_close_since_entry = -np.inf

    return entries, exits