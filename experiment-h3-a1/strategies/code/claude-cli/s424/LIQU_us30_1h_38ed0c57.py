import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_window": (4, 16, "int"),
    "drop_sd": (1.0, 3.5, "float"),
    "close_pos_min": (0.4, 0.8, "float"),
    "vol_ratio_min": (1.2, 3.5, "float"),
    "hold_bars": (4, 16, "int"),
}


def indicators(df, drop_window, drop_sd, close_pos_min, vol_ratio_min, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret1 = close.pct_change()

    cum_ret = close.pct_change(periods=drop_window)

    ret_std = ret1.rolling(250, min_periods=50).std()

    drop_threshold = -drop_sd * ret_std * np.sqrt(float(drop_window))

    vol_ma = volume.rolling(50, min_periods=10).mean()
    vol_ratio = volume / vol_ma

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range
    close_pos = close_pos.fillna(0.5)

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["drop_threshold"] = drop_threshold
    out["ret_std"] = ret_std
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["drop_ok"] = cum_ret < drop_threshold
    out["vol_ok"] = vol_ratio >= vol_ratio_min
    out["close_pos_ok"] = close_pos >= close_pos_min
    return out


def generate_signals(df, drop_window, drop_sd, close_pos_min, vol_ratio_min, hold_bars):
    ind = indicators(df, drop_window, drop_sd, close_pos_min, vol_ratio_min, hold_bars)

    entry_signal = (
        ind["drop_ok"].fillna(False)
        & ind["vol_ok"].fillna(False)
        & ind["close_pos_ok"].fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan

    entry_sig_arr = entry_signal.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if close_arr[i] > entry_high:
                exit_now = True
            elif close_arr[i] < entry_low:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                continue

        if not in_position and entry_sig_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]
            entry_low = low_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits