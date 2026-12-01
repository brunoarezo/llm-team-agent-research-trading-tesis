import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sig_n": (10, 60, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "ma_n": (5, 40, "int"),
}


def indicators(df, sig_n, k_sigma, vol_n, vol_mult, ma_n):
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    bar_return = close.pct_change()

    two_bar_down = (close < open_) & (close.shift(1) < open_.shift(1))

    two_bar_return = (close / close.shift(2)) - 1.0

    ret_std = bar_return.rolling(sig_n, min_periods=sig_n).std()
    down_threshold = -k_sigma * ret_std

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_expansion = volume / vol_avg

    ma_close = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["two_bar_down"] = two_bar_down.astype(float)
    out["two_bar_return"] = two_bar_return
    out["ret_std"] = ret_std
    out["down_threshold"] = down_threshold
    out["vol_avg"] = vol_avg
    out["vol_expansion"] = vol_expansion
    out["ma_close"] = ma_close
    return out


def generate_signals(df, sig_n, k_sigma, vol_n, vol_mult, ma_n):
    ind = indicators(df, sig_n, k_sigma, vol_n, vol_mult, ma_n)
    close = df["close"]

    two_bar_down_closed = ind["two_bar_down"].shift(1).fillna(0).astype(bool)
    two_bar_return_closed = ind["two_bar_return"].shift(1)
    down_threshold_closed = ind["down_threshold"].shift(1)
    vol_expansion_closed = ind["vol_expansion"].shift(1)

    cond_a = two_bar_down_closed
    cond_b = two_bar_return_closed < down_threshold_closed
    cond_c = vol_expansion_closed > vol_mult

    entries = (cond_a & cond_b & cond_c).fillna(False)

    ma_prev = ind["ma_close"].shift(1)
    close_prev = close.shift(1)
    exit_ma = (close_prev > ma_prev).fillna(False)

    in_position = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    bars_since_entry = 0
    holding = False

    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if holding:
            bars_since_entry += 1
            if exit_ma_arr[i] or bars_since_entry >= ma_n:
                exits_arr[i] = True
                holding = False
                bars_since_entry = 0
        if not holding and entries_arr[i]:
            holding = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits