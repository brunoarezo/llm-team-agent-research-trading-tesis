import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "trend_n": (30, 150, "int"),
    "vol_n": (20, 80, "int"),
    "exit_n": (10, 50, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, donchian_n, trend_n, vol_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    trend_sma = close.rolling(trend_n).mean()
    vol_median = volume.shift(1).rolling(vol_n).median()
    exit_low = close.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["trend_sma"] = trend_sma
    out["vol_median"] = vol_median
    out["exit_low"] = exit_low
    out["volume"] = volume
    out["close"] = close
    out["hold_max"] = hold_max
    return out


def generate_signals(df, donchian_n, trend_n, vol_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    trend_sma = close.rolling(trend_n).mean()
    vol_median = volume.shift(1).rolling(vol_n).median()
    exit_low = close.shift(1).rolling(exit_n).min()

    breakout = close > donchian_high
    trend_ok = close > trend_sma
    vol_ok = volume > vol_median

    raw_entry = breakout & trend_ok & vol_ok
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    exit_low_vals = exit_low.values
    entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_signal = False
            if not np.isnan(exit_low_vals[i]) and close_vals[i] < exit_low_vals[i]:
                exit_signal = True
            if bars_in_trade >= hold_max:
                exit_signal = True
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits