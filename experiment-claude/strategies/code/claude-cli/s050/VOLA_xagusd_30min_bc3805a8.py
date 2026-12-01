import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_ma_period": (50, 150, "int"),
    "act_mult": (1.5, 5.0, "float"),
    "lower_third": (0.15, 0.45, "float"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, vol_ma_period, act_mult, lower_third, hold_max, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_ma = volume.rolling(vol_ma_period, min_periods=vol_ma_period).mean()
    act = volume / vol_ma

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    bearish = close < open_

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["close_pos"] = close_pos
    out["bearish"] = bearish.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, vol_ma_period, act_mult, lower_third, hold_max, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_ma = volume.rolling(vol_ma_period, min_periods=vol_ma_period).mean()
    act = volume / vol_ma

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    bearish = close < open_

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    entries = (act > act_mult) & bearish & (close_pos < lower_third)
    entries = entries.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    stop_level = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = close_arr[i] > entry_high
            hit_stop = close_arr[i] < stop_level
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                stop_level = np.nan
                bars_in_trade = 0

        if (not in_position) and entries_arr[i]:
            a = atr_arr[i]
            if not np.isnan(a):
                in_position = True
                entry_idx = i
                entry_high = high_arr[i]
                stop_level = low_arr[i] - stop_atr * a
                bars_in_trade = 0
            else:
                entries_arr[i] = False

    entries_series = pd.Series(entries_arr, index=df.index)
    exits_series = pd.Series(exits_arr, index=df.index)

    return entries_series, exits_series