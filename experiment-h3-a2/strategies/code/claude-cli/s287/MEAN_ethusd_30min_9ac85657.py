import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (3, 12, "int"),
    "drop_k": (1.0, 4.0, "float"),
    "vol_window": (30, 150, "int"),
    "tick_ratio": (0.3, 0.95, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, drop_bars, drop_k, vol_window, tick_ratio, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret_cum = close.pct_change(drop_bars)

    ret_1 = close.pct_change(1)
    roll_std = ret_1.rolling(vol_window, min_periods=vol_window).std()
    vol_thr = ret_1.rolling(vol_window, min_periods=vol_window).apply(
        lambda x: np.nan, raw=True
    )
    # horizon-scaled std threshold: sqrt(drop_bars) * std(1-bar) as a proxy
    thr = -drop_k * roll_std * np.sqrt(drop_bars)

    tick_max_drop = volume.rolling(drop_bars, min_periods=drop_bars).max()
    tick_curr = volume
    tick_ratio_val = tick_curr / tick_max_drop

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (close - df["low"]) / bar_range

    close_before_drop = close.shift(drop_bars)

    out = pd.DataFrame(index=df.index)
    out["ret_cum"] = ret_cum
    out["thr"] = thr
    out["tick_ratio_val"] = tick_ratio_val
    out["close_pos"] = close_pos
    out["close_before_drop"] = close_before_drop
    out["roll_std"] = roll_std
    return out


def generate_signals(df, drop_bars, drop_k, vol_window, tick_ratio, hold_max):
    ind = indicators(df, drop_bars, drop_k, vol_window, tick_ratio, hold_max)

    cond_drop = ind["ret_cum"] < ind["thr"]
    cond_exhaust = ind["tick_ratio_val"] < tick_ratio
    cond_upper_half = ind["close_pos"] > 0.5

    entries = (cond_drop & cond_exhaust & cond_upper_half).fillna(False)

    n = len(df)
    close = df["close"].values
    close_before_drop = ind["close_before_drop"].values
    entries_arr = entries.values

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_price = np.nan

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_price = close_before_drop[i]
            continue

        if in_position:
            recovered = (
                not np.isnan(target_price) and close[i] >= target_price
            )
            timed_out = (i - entry_idx) >= hold_max
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                entry_idx = -1
                target_price = np.nan

    exits = pd.Series(exits, index=df.index)

    return entries, exits