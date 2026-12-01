import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (60, 200, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "trend_ma": (100, 300, "int"),
    "exit_ma": (10, 40, "int"),
    "atr_period": (10, 30, "int"),
}


def indicators(df, vol_lookback, entry_z, trend_ma, exit_ma, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_2b = close.pct_change(2)
    std_2b = ret_2b.rolling(vol_lookback).std()
    z_2b = ret_2b / std_2b

    ma_trend = close.rolling(trend_ma).mean()
    ma_exit = close.rolling(exit_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_2b"] = ret_2b
    out["std_2b"] = std_2b
    out["z_2b"] = z_2b
    out["ma_trend"] = ma_trend
    out["ma_exit"] = ma_exit
    out["atr"] = atr
    return out


def generate_signals(df, vol_lookback, entry_z, trend_ma, exit_ma, atr_period):
    close = df["close"]
    ind = indicators(df, vol_lookback, entry_z, trend_ma, exit_ma, atr_period)

    z_2b = ind["z_2b"]
    ma_trend = ind["ma_trend"]
    ma_exit = ind["ma_exit"]
    atr = ind["atr"]

    valid = z_2b.notna() & ma_trend.notna() & ma_exit.notna() & atr.notna()

    entries = valid & (z_2b < -entry_z) & (close > ma_trend)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_price = np.nan
    stop_price = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_exit_arr = ma_exit.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0
                entry_price = close_arr[i]
                stop_price = entry_price - 1.5 * atr_arr[i]
        else:
            bars_in_pos += 1
            price = close_arr[i]
            hit_ma = price > ma_exit_arr[i]
            hit_time = bars_in_pos >= 12
            hit_stop = price <= stop_price

            if hit_ma or hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                entry_price = np.nan
                stop_price = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits