import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "ret_k": (1.0, 4.0, "float"),
    "tick_mult": (1.2, 4.0, "float"),
    "exit_ma": (3, 30, "int"),
    "max_hold": (4, 48, "int"),
}


def indicators(df, vol_window, ret_k, tick_mult, exit_ma, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_window, min_periods=vol_window).std()
    vol_median = volume.rolling(vol_window, min_periods=vol_window).median()
    tick_ratio = volume / vol_median.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    exit_ma_series = close.rolling(exit_ma, min_periods=exit_ma).mean()

    entry_threshold = -ret_k * ret_std
    tick_threshold = tick_mult * vol_median

    out = pd.DataFrame(
        {
            "ret": ret,
            "ret_std": ret_std,
            "tick_ratio": tick_ratio,
            "close_pos": close_pos,
            "exit_ma": exit_ma_series,
            "entry_threshold": entry_threshold,
            "tick_threshold": tick_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, ret_k, tick_mult, exit_ma, max_hold):
    ind = indicators(df, vol_window, ret_k, tick_mult, exit_ma, max_hold)
    close = df["close"]

    capitulation = ind["close_pos"] < (1.0 / 3.0)
    entry_cond = (
        (ind["ret"] < ind["entry_threshold"])
        & (ind["tick_ratio"] > tick_mult)
        & capitulation
    ).fillna(False).to_numpy()

    close_v = close.to_numpy()
    ret_std_v = ind["ret_std"].to_numpy()
    exit_ma_v = ind["exit_ma"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_price = close_v[i]
                entry_idx = i
                std_i = ret_std_v[i]
                if np.isnan(std_i):
                    std_i = 0.0
                stop_price = entry_price * (1.0 - ret_k * std_i)
        else:
            price = close_v[i]
            ma_val = exit_ma_v[i]
            bars_held = i - entry_idx

            cond_ma = (not np.isnan(ma_val)) and (price > ma_val)
            cond_time = bars_held >= max_hold
            cond_stop = price <= stop_price

            if cond_ma or cond_time or cond_stop:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits