import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_band": (0.5, 3.0, "float"),
    "range_pct": (60.0, 95.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_ma, k_band, range_pct, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_ma_i = int(round(n_ma))
    hold_max_i = int(round(hold_max))

    ma = close.rolling(window=n_ma_i, min_periods=n_ma_i).mean()
    ret = close.pct_change()
    ret_std = ret.rolling(window=n_ma_i, min_periods=n_ma_i).std()

    lower_band = ma - k_band * ret_std * close

    bar_range = high - low
    range_rank = bar_range.rolling(window=n_ma_i, min_periods=n_ma_i).apply(
        lambda x: (x[-1] >= x).sum() / len(x) * 100.0, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_std"] = ret_std
    out["lower_band"] = lower_band
    out["bar_range"] = bar_range
    out["range_rank"] = range_rank
    out["range_pct_threshold"] = range_pct
    out["hold_max"] = hold_max_i

    return out


def generate_signals(df, n_ma, k_band, range_pct, hold_max):
    close = df["close"]

    ind = indicators(df, n_ma, k_band, range_pct, hold_max)
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    range_rank = ind["range_rank"]
    hold_max_i = int(round(hold_max))

    valid = ma.notna() & lower_band.notna() & range_rank.notna()

    below_band = close < lower_band
    range_ok = range_rank <= range_pct

    entries = valid & below_band & range_ok

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    ma_valid_arr = ma.notna().to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            back_above_ma = ma_valid_arr[i] and (close_arr[i] > ma_arr[i])
            time_exit = bars_held >= hold_max_i
            if back_above_ma or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits