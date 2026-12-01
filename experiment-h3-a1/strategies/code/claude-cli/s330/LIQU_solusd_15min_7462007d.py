import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_drop": (4, 16, "int"),
    "k_drop": (1.0, 3.5, "float"),
    "n_vol": (20, 100, "int"),
    "mult_tick": (1.2, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_drop, k_drop, n_vol, mult_tick, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret1 = close.pct_change()
    drop_ret = close.pct_change(n_drop)
    ret_std = ret1.rolling(n_vol).std()
    drop_threshold = -k_drop * ret_std

    vol_ma = volume.rolling(n_vol).mean()
    vol_ratio = volume / vol_ma

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    max_prev_n = close.shift(1).rolling(n_drop).max()

    out = pd.DataFrame(index=df.index)
    out["drop_ret"] = drop_ret
    out["drop_threshold"] = drop_threshold
    out["ret_std"] = ret_std
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["max_prev_n"] = max_prev_n
    return out


def generate_signals(df, n_drop, k_drop, n_vol, mult_tick, hold_max):
    ind = indicators(df, n_drop, k_drop, n_vol, mult_tick, hold_max)

    cond_drop = ind["drop_ret"] < ind["drop_threshold"]
    cond_vol = ind["vol_ratio"] > mult_tick
    cond_pos = ind["close_pos"] < (1.0 / 3.0)

    raw_signal = (cond_drop & cond_vol & cond_pos).fillna(False)

    entries = raw_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]

    in_position = False
    entry_idx = -1
    target_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close.iloc[i] > target_price or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

        if entries.iloc[i] and not in_position:
            in_position = True
            entry_idx = i
            target_price = ind["max_prev_n"].iloc[i]
            if np.isnan(target_price):
                in_position = False

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits