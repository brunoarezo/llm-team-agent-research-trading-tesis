import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 120, "int"),
    "ext_atr": (0.5, 3.5, "float"),
    "atr_len": (10, 60, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, ma_len, ext_atr, atr_len, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    dist_below_ma = ma - close
    ext_threshold = ext_atr * atr

    vol_median = volume.rolling(ma_len, min_periods=ma_len).median()
    vol_ratio = volume / vol_median

    bar_mid = (high + low) / 2.0
    lower_half_close = (close < bar_mid).astype(float)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "dist_below_ma": dist_below_ma,
            "ext_threshold": ext_threshold,
            "vol_ratio": vol_ratio,
            "vol_mult_threshold": pd.Series(vol_mult, index=df.index),
            "lower_half_close": lower_half_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, ext_atr, atr_len, vol_mult, hold_bars):
    ind = indicators(df, ma_len, ext_atr, atr_len, vol_mult, hold_bars)
    close = df["close"]

    ma = ind["ma"]
    dist_below_ma = ind["dist_below_ma"]
    ext_threshold = ind["ext_threshold"]
    vol_ratio = ind["vol_ratio"]
    lower_half_close = ind["lower_half_close"]

    valid = ma.notna() & ext_threshold.notna() & vol_ratio.notna()

    cond_extended = dist_below_ma >= ext_threshold
    cond_volume = vol_ratio >= vol_mult
    cond_lower_half = lower_half_close > 0.5

    raw_entry = valid & cond_extended & cond_volume & cond_lower_half

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            crossed_above_ma = (
                pd.notna(ma.iloc[i]) and close.iloc[i] > ma.iloc[i]
            )
            held_long_enough = (i - entry_idx) >= hold_bars

            if crossed_above_ma or held_long_enough:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits