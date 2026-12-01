import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_bars": (2, 8, "int"),
    "vol_n": (10, 40, "int"),
    "tic_decay": (0.5, 1.0, "float"),
    "ma_n": (10, 50, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, down_bars, vol_n, tic_decay, ma_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    down_move = (close < close.shift(1)).astype(int)

    def _run_length(mask):
        run = np.zeros(len(mask), dtype=float)
        count = 0
        vals = mask.values
        for i in range(len(vals)):
            if vals[i] == 1:
                count += 1
            else:
                count = 0
            run[i] = count
        return pd.Series(run, index=mask.index)

    n_down = _run_length(down_move)

    vol_fast = volume.rolling(3, min_periods=3).mean()
    vol_slow = volume.rolling(vol_n, min_periods=vol_n).mean()
    tic_ratio = vol_fast / vol_slow

    ma_close = close.rolling(ma_n, min_periods=ma_n).mean()

    prior_high = close.shift(1).rolling(down_bars, min_periods=down_bars).max()

    out = pd.DataFrame(index=df.index)
    out["n_down"] = n_down
    out["tic_ratio"] = tic_ratio
    out["ma_close"] = ma_close
    out["prior_high"] = prior_high
    out["close"] = close
    return out


def generate_signals(df, down_bars, vol_n, tic_decay, ma_n, hold_max):
    ind = indicators(df, down_bars, vol_n, tic_decay, ma_n, hold_max)

    close = df["close"]
    n_down = ind["n_down"]
    tic_ratio = ind["tic_ratio"]
    ma_close = ind["ma_close"]
    prior_high = ind["prior_high"]

    valid = tic_ratio.notna() & ma_close.notna() & prior_high.notna()

    entries = (
        valid
        & (n_down >= down_bars)
        & (tic_ratio < tic_decay)
        & (close < ma_close)
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_prior_high = np.nan

    entries_arr = entries.values
    close_arr = close.values
    ma_arr = ma_close.values
    prior_high_arr = prior_high.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_ma = (not np.isnan(ma_arr[i])) and close_arr[i] > ma_arr[i]
            cond_high = (not np.isnan(entry_prior_high)) and close_arr[i] > entry_prior_high
            cond_time = bars_held >= hold_max
            if cond_ma or cond_high or cond_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_prior_high = np.nan
                # allow re-entry evaluation on same bar not needed since entries already fixed
        else:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_prior_high = prior_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits