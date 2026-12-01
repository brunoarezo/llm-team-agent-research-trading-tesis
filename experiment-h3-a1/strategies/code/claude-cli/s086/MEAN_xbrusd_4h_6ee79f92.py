import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 10, "int"),
    "range_ratio": (0.3, 1.2, "float"),
    "ma_period": (20, 100, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_seq, range_ratio, ma_period, stop_atr, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    down_bar = (close < open_).astype(float)
    seq_down_count = down_bar.rolling(n_seq).sum()

    rng = high - low
    seq_avg_range = rng.rolling(n_seq).mean()
    long_avg_range = rng.rolling(50).mean()
    range_ratio_value = seq_avg_range / long_avg_range

    ma = close.rolling(ma_period).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()

    seq_high = high.rolling(n_seq).max()
    seq_low = low.rolling(n_seq).min()

    out = pd.DataFrame(
        {
            "down_bar": down_bar,
            "seq_down_count": seq_down_count,
            "range": rng,
            "seq_avg_range": seq_avg_range,
            "long_avg_range": long_avg_range,
            "range_ratio_value": range_ratio_value,
            "ma": ma,
            "atr": atr,
            "seq_high": seq_high,
            "seq_low": seq_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_seq, range_ratio, ma_period, stop_atr, hold_max):
    ind = indicators(df, n_seq, range_ratio, ma_period, stop_atr, hold_max)
    close = df["close"]

    entry_cond = (
        (ind["seq_down_count"] == n_seq)
        & (ind["range_ratio_value"] < range_ratio)
        & (close < ind["ma"])
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    seq_high_vals = ind["seq_high"].values
    seq_low_vals = ind["seq_low"].values
    atr_vals = ind["atr"].values
    entry_cond_vals = entry_cond.values

    in_position = False
    bars_held = 0
    cur_seq_high = np.nan
    cur_seq_low = np.nan

    for t in range(n):
        if not in_position:
            if entry_cond_vals[t]:
                in_position = True
                bars_held = 0
                cur_seq_high = seq_high_vals[t]
                cur_seq_low = seq_low_vals[t]
                entries[t] = True
        else:
            bars_held += 1
            stop_level = cur_seq_low - stop_atr * atr_vals[t]
            hit_target = close_vals[t] > cur_seq_high
            hit_stop = close_vals[t] < stop_level
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits[t] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s