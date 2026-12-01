import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "ret_sigma": (1.0, 3.5, "float"),
    "vol_n": (10, 60, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, ma_n, k_sigma, ret_sigma, vol_n, hold_bars):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std_ma = close.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = ma - k_sigma * std_ma

    ret = close.pct_change()
    std_ret = ret.rolling(window=vol_n, min_periods=vol_n).std()
    ret_threshold = -ret_sigma * std_ret

    out = pd.DataFrame(
        {
            "ma": ma,
            "std_ma": std_ma,
            "lower_band": lower_band,
            "ret": ret,
            "std_ret": std_ret,
            "ret_threshold": ret_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k_sigma, ret_sigma, vol_n, hold_bars):
    ind = indicators(df, ma_n, k_sigma, ret_sigma, vol_n, hold_bars)
    close = df["close"]

    raw_entry = (close < ind["lower_band"]) & (ind["ret"] < ind["ret_threshold"])
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    close_vals = close.to_numpy(copy=True)
    ma_vals = ind["ma"].to_numpy(copy=True)
    raw_entry_vals = raw_entry.to_numpy(copy=True)

    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            ma_i = ma_vals[i]
            mean_reverted = (not np.isnan(ma_i)) and (close_vals[i] >= ma_i)
            time_exit = bars_held >= hold_bars
            if mean_reverted or time_exit:
                exits_list[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries_list[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_list, index=df.index)
    exits = pd.Series(exits_list, index=df.index)
    return entries, exits