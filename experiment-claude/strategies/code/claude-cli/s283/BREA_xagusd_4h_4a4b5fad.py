import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "trail_n": (3, 25, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, break_n, vol_mult, trail_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de los high de las últimas break_n barras, excluyendo la actual
    rolling_high_max = high.shift(1).rolling(window=break_n, min_periods=break_n).max()

    # Media de volumen de las últimas break_n barras, excluyendo la actual
    rolling_vol_mean = volume.shift(1).rolling(window=break_n, min_periods=break_n).mean()

    # Mínimo de los low de las últimas trail_n barras, excluyendo la actual
    rolling_low_min = low.shift(1).rolling(window=trail_n, min_periods=trail_n).min()

    vol_ratio = volume / rolling_vol_mean

    out = pd.DataFrame(index=df.index)
    out["rolling_high_max"] = rolling_high_max
    out["rolling_vol_mean"] = rolling_vol_mean
    out["rolling_low_min"] = rolling_low_min
    out["vol_ratio"] = vol_ratio
    out["close"] = close
    return out


def generate_signals(df, break_n, vol_mult, trail_n, max_hold):
    ind = indicators(df, break_n, vol_mult, trail_n, max_hold)
    close = df["close"]

    breakout_cond = close > ind["rolling_high_max"]
    volume_cond = ind["vol_ratio"] > vol_mult
    entry_signal = (breakout_cond & volume_cond).fillna(False)

    trail_exit_cond = (close < ind["rolling_low_min"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_signal.to_numpy()
    trail_exit_arr = trail_exit_cond.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if trail_exit_arr[i] or bars_in_position >= max_hold:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits