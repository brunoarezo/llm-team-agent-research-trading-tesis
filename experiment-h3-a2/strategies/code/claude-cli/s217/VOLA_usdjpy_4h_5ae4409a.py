import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 3.5, "float"),
    "close_pos_max": (0.15, 0.5, "float"),
    "tp_atr": (0.5, 3.0, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, atr_n, exp_mult, close_pos_max, tp_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr
    close_position = (close - low) / bar_range.replace(0, np.nan)
    bearish = (close < open_).astype(float)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "close_position": close_position,
            "bearish": bearish,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, exp_mult, close_pos_max, tp_atr, hold_bars):
    ind = indicators(df, atr_n, exp_mult, close_pos_max, tp_atr, hold_bars)

    close = df["close"]
    open_ = df["open"]
    high = df["high"]

    raw_setup = (
        (ind["range_ratio"] > exp_mult)
        & (close < open_)
        & (ind["close_position"] < close_pos_max)
        & ind["atr"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_values = close.values
    high_values = high.values
    atr_values = ind["atr"].values
    raw_values = raw_setup.values

    in_position = False
    entry_i = -1
    entry_close = np.nan
    entry_high = np.nan

    for i in range(n):
        if not in_position:
            if raw_values[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                entry_close = close_values[i]
                entry_high = high_values[i]
        else:
            bars_since_entry = i - entry_i
            atr_at_entry = atr_values[entry_i]
            if np.isnan(atr_at_entry):
                tp_level = np.inf
            else:
                tp_level = entry_close + tp_atr * atr_at_entry

            hit_range_normal = close_values[i] > entry_high
            hit_tp = close_values[i] > tp_level
            hit_time = bars_since_entry >= hold_bars

            if hit_range_normal or hit_tp or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                entry_close = np.nan
                entry_high = np.nan

    return entries, exits