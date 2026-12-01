import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "mult_vol": (1.3, 4.0, "float"),
    "mult_ret": (0.3, 2.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_vol, mult_vol, mult_ret, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    vol_ma = volume.rolling(n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_ma

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_vol, min_periods=n_vol).mean()

    ret_atr_ratio = ret.abs() / (atr / close)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["ret_atr_ratio"] = ret_atr_ratio
    return out


def generate_signals(df, n_vol, mult_vol, mult_ret, hold_bars):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, n_vol, mult_vol, mult_ret, hold_bars)
    ret = ind["ret"]
    vol_ratio = ind["vol_ratio"]
    ret_atr_ratio = ind["ret_atr_ratio"]

    valid = vol_ratio.notna() & ret_atr_ratio.notna()

    entries = (
        valid
        & (ret < 0)
        & (vol_ratio > mult_vol)
        & (ret_atr_ratio < mult_ret)
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()

    for i in entry_idx:
        entry_high = high_arr[i]
        target_time_exit = i + hold_bars
        exit_pos = None
        j_end = min(target_time_exit, n - 1)
        for j in range(i + 1, j_end + 1):
            if close_arr[j] > entry_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = j_end
        if exit_pos > i:
            exits.iloc[exit_pos] = True

    return entries, exits