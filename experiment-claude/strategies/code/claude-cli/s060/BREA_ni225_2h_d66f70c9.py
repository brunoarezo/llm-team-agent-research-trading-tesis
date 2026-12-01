import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 40, "int"),
    "exit_n": (5, 20, "int"),
    "atr_n": (7, 30, "int"),
    "vol_median_n": (50, 150, "int"),
    "max_hold": (10, 60, "int"),
}


def indicators(df, donchian_n, exit_n, atr_n, vol_median_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_median = atr.rolling(vol_median_n).median()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["vol_regime_active"] = atr > atr_median
    return out


def generate_signals(df, donchian_n, exit_n, atr_n, vol_median_n, max_hold):
    ind = indicators(df, donchian_n, exit_n, atr_n, vol_median_n, max_hold)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    vol_ok = ind["vol_regime_active"]

    entries = (breakout & vol_ok).fillna(False)

    exit_channel = (close < ind["donchian_low_exit"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if exit_channel_arr[i] or bars_in_position >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        elif entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits