import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (300, 1200, "int"),
    "n_drop": (4, 20, "int"),
    "drop_k": (1.5, 4.0, "float"),
    "vol_n": (20, 100, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_slow, n_drop, drop_k, vol_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    trend_ma = close.rolling(ma_slow, min_periods=ma_slow).mean()

    ret_1 = close.pct_change()
    drop_ret = close.pct_change(n_drop)

    roll_std = ret_1.rolling(vol_n, min_periods=vol_n).std()
    drop_vol_norm = roll_std * np.sqrt(n_drop)

    drop_z = drop_ret / drop_vol_norm.replace(0, np.nan)

    vol_ma = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_ma.replace(0, np.nan)

    trend_intact = close > trend_ma
    window_start_close = close.shift(n_drop)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["drop_ret"] = drop_ret
    out["drop_vol_norm"] = drop_vol_norm
    out["drop_z"] = drop_z
    out["vol_ratio"] = vol_ratio
    out["trend_intact"] = trend_intact
    out["window_start_close"] = window_start_close

    return out


def generate_signals(df, ma_slow, n_drop, drop_k, vol_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_slow, n_drop, drop_k, vol_n, hold_max)

    trend_intact = ind["trend_intact"]
    drop_z = ind["drop_z"]
    vol_ratio = ind["vol_ratio"]
    trend_ma = ind["trend_ma"]
    window_start_close = ind["window_start_close"]

    valid = trend_ma.notna() & drop_z.notna() & vol_ratio.notna() & window_start_close.notna()

    panic_drop = drop_z < -drop_k
    volume_confirm = vol_ratio > 1.0

    signal = valid & trend_intact & panic_drop & volume_confirm

    entries = signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    trend_ma_arr = trend_ma.to_numpy()
    window_start_arr = window_start_close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(close_arr[i])) and close_arr[i] >= target_level
            invalidated = (not np.isnan(trend_ma_arr[i])) and close_arr[i] < trend_ma_arr[i]
            timed_out = bars_held >= hold_max

            if recovered or invalidated or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_level = window_start_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits