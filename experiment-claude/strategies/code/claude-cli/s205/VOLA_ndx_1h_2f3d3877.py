import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rng_k": (1.0, 3.5, "float"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, atr_n, rng_k, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_avg = tr.rolling(atr_n).mean().shift(1)
    bar_range = high - low
    rolling_min_low = low.rolling(atr_n).min()
    mid_level = low + 0.5 * bar_range
    threshold = rng_k * atr_avg

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_avg": atr_avg,
            "bar_range": bar_range,
            "rolling_min_low": rolling_min_low,
            "mid_level": mid_level,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, rng_k, hold_bars):
    ind = indicators(df, atr_n, rng_k, hold_bars)
    high = df["high"]
    low = df["low"]
    close = df["close"]

    shock = (
        (ind["bar_range"] > ind["threshold"])
        & (low <= ind["rolling_min_low"])
        & (close > ind["mid_level"])
    )
    shock = shock.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    shock_high = np.nan
    shock_low = np.nan

    for i in range(n):
        if not in_position:
            if shock.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                shock_high = high.iloc[i]
                shock_low = low.iloc[i]
        else:
            bars_held = i - entry_idx
            hit_target = high.iloc[i] > shock_high
            hit_stop = low.iloc[i] < shock_low
            time_exit = bars_held >= hold_bars
            if hit_target or hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                shock_high = np.nan
                shock_low = np.nan

    return entries, exits