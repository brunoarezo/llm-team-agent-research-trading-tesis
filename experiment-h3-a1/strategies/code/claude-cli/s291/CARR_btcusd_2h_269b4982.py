import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "vol_ratio": (0.5, 0.95, "float"),
    "n_ma": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_vol, vol_ratio, n_ma, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(window=n_vol, min_periods=n_vol).std()
    vol_median_250 = realized_vol.rolling(window=250, min_periods=n_vol).median()
    vol_threshold = vol_ratio * vol_median_250

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    last_bar_return = log_ret

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_median_250"] = vol_median_250
    out["vol_threshold"] = vol_threshold
    out["ma"] = ma
    out["last_bar_return"] = last_bar_return
    out["close_above_ma"] = close > ma
    return out


def generate_signals(df, n_vol, vol_ratio, n_ma, hold_bars):
    ind = indicators(df, n_vol, vol_ratio, n_ma, hold_bars)

    close = df["close"]

    vol_ok = ind["realized_vol"] < ind["vol_threshold"]
    above_ma = close > ind["ma"]
    last_ret_positive = ind["last_bar_return"] > 0

    entry_signal = (vol_ok & above_ma & last_ret_positive).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    below_ma = (close < ind["ma"]).fillna(False)

    in_position = False
    bars_in_trade = 0

    entry_arr = entry_signal.values
    below_ma_arr = below_ma.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= hold_bars or below_ma_arr[i]:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entry_arr[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits