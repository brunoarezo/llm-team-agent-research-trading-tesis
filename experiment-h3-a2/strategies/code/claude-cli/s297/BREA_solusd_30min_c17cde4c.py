import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "trend_n": (30, 150, "int"),
    "exit_n": (5, 30, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    trend_sma = close.shift(1).rolling(trend_n).mean()
    exit_low = close.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["trend_sma"] = trend_sma
    out["exit_low"] = exit_low
    out["close"] = close
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    trend_sma = close.shift(1).rolling(trend_n).mean()
    exit_low = close.shift(1).rolling(exit_n).min()

    entries_raw = (close > donchian_high) & (close > trend_sma)
    entries_raw = entries_raw.fillna(False)

    exit_signal_raw = (close < exit_low).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    idx = df.index
    entries_arr = entries_raw.to_numpy()
    exit_arr = exit_signal_raw.to_numpy()
    entries_out = np.zeros(len(idx), dtype=bool)
    exits_out = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_out, index=idx)
    exits = pd.Series(exits_out, index=idx)

    return entries, exits