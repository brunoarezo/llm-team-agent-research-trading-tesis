import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (3, 15, "int"),
    "n_trend": (10, 60, "int"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_mom, n_trend, n_vol, hold_bars):
    close = df["close"]
    volume = df["volume"]

    mom = close - close.shift(n_mom)
    sma_trend = close.rolling(n_trend).mean()
    sma_vol = volume.rolling(n_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["close_shifted_n_mom"] = close.shift(n_mom)
    out["sma_trend"] = sma_trend
    out["sma_vol"] = sma_vol
    out["volume"] = volume
    return out


def generate_signals(df, n_mom, n_trend, n_vol, hold_bars):
    close = df["close"]
    volume = df["volume"]

    close_shift = close.shift(n_mom)
    sma_trend = close.rolling(n_trend).mean()
    sma_vol = volume.rolling(n_vol).mean()

    cond_mom = close > close_shift
    cond_trend = close > sma_trend
    cond_vol = volume > sma_vol

    entries = (cond_mom & cond_trend & cond_vol).fillna(False)

    exit_signal = (close < close_shift).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_signal_arr[i] or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits