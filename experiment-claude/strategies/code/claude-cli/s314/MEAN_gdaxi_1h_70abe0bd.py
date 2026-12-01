import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (4, 20, "int"),
    "drop_mult": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_ratio": (0.3, 1.2, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_bars, drop_mult, atr_n, vol_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret_n = close.pct_change(n_bars)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    vol_sum = volume.rolling(n_bars).sum()

    bars_per_session = 24
    sessions = 20
    window = bars_per_session * sessions
    median_vol_sum = vol_sum.rolling(window, min_periods=n_bars * 3).median()

    rolling_min = low.rolling(n_bars).min()

    sma_exit = close.rolling(n_bars * 2).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["atr"] = atr
    out["vol_sum"] = vol_sum
    out["median_vol_sum"] = median_vol_sum
    out["rolling_min"] = rolling_min
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, n_bars, drop_mult, atr_n, vol_ratio, hold_max):
    close = df["close"]
    ind = indicators(df, n_bars, drop_mult, atr_n, vol_ratio, hold_max)

    cond_drop = ind["ret_n"] < (-drop_mult * ind["atr"] / close)
    cond_low_vol = ind["vol_sum"] < (vol_ratio * ind["median_vol_sum"])
    cond_not_new_low = close > ind["rolling_min"]

    entry_signal = (cond_drop & cond_low_vol & cond_not_new_low).fillna(False)
    exit_signal_cond = (close > ind["sma_exit"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_signal.to_numpy()
    exit_cond_vals = exit_signal_cond.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_cond_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits