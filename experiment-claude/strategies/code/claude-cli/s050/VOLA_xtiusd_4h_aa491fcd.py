import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "k": (0.5, 3.0, "float"),
    "vol_ratio": (0.3, 1.2, "float"),
    "vol_lookback": (10, 40, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, n_down, k, vol_ratio, vol_lookback, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std100 = ret.rolling(100, min_periods=100).std()

    is_down_bar = (close < open_).astype(float)
    down_streak = (
        is_down_bar.rolling(n_down, min_periods=n_down)
        .apply(lambda x: 1.0 if x.sum() == n_down else 0.0, raw=True)
    )

    cum_ret_ndown = close.pct_change(n_down)

    vol_mean20 = volume.rolling(vol_lookback, min_periods=vol_lookback).mean()
    vol_contraction_ratio = volume / vol_mean20

    seq_high = df["high"].rolling(n_down, min_periods=n_down).max()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std100"] = ret_std100
    out["down_streak"] = down_streak
    out["cum_ret_ndown"] = cum_ret_ndown
    out["vol_mean20"] = vol_mean20
    out["vol_contraction_ratio"] = vol_contraction_ratio
    out["seq_high"] = seq_high
    out["threshold"] = -k * ret_std100
    return out


def generate_signals(df, n_down, k, vol_ratio, vol_lookback, hold_max):
    ind = indicators(df, n_down, k, vol_ratio, vol_lookback, hold_max)
    close = df["close"]

    cond_streak = ind["down_streak"] == 1.0
    cond_magnitude = ind["cum_ret_ndown"] < ind["threshold"]
    cond_vol_contraction = ind["vol_contraction_ratio"] < vol_ratio

    valid = ind["ret_std100"].notna() & ind["vol_mean20"].notna() & ind["cum_ret_ndown"].notna()

    entries = cond_streak & cond_magnitude & cond_vol_contraction & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    target_level = np.nan

    entries_arr = entries.to_numpy()
    seq_high_arr = ind["seq_high"].to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            reached_target = (not np.isnan(target_level)) and (close_arr[i] > target_level)
            timed_out = bars_in_pos >= hold_max
            if reached_target or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                target_level = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            target_level = seq_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits