import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (5, 30, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "sma_n": (50, 200, "int"),
    "exit_n": (3, 20, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, donchian_n, vol_mult, sma_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    prior_close_high = close.shift(1).rolling(donchian_n).max()
    prior_close_low = close.shift(1).rolling(exit_n).min()
    avg_volume_40 = volume.shift(1).rolling(40).mean()
    sma_long = close.shift(1).rolling(sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_close_high"] = prior_close_high
    out["prior_close_low"] = prior_close_low
    out["avg_volume_40"] = avg_volume_40
    out["volume_ratio"] = volume / avg_volume_40
    out["sma_long"] = sma_long
    out["close"] = close
    return out


def generate_signals(df, donchian_n, vol_mult, sma_n, exit_n, hold_max):
    ind = indicators(df, donchian_n, vol_mult, sma_n, exit_n, hold_max)
    close = df["close"]

    breakout = close > ind["prior_close_high"]
    volume_confirm = ind["volume_ratio"] >= vol_mult
    trend_filter = close > ind["sma_long"]

    entries_raw = breakout & volume_confirm & trend_filter
    entries_raw = entries_raw.fillna(False)

    exit_signal = close < ind["prior_close_low"]
    exit_signal = exit_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries_raw.to_numpy()
    exit_arr = exit_signal.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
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

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits