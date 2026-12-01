import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_avg_n": (10, 40, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, donchian_n, vol_mult, vol_avg_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    prev_high_max = prev_close.rolling(donchian_n).max()

    prev_volume = volume.shift(1)
    vol_avg = prev_volume.rolling(vol_avg_n).mean()
    vol_ratio = prev_volume / vol_avg

    prev_low_min = prev_close.rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = prev_high_max
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["exit_low"] = prev_low_min
    out["breakout_raw"] = close - prev_high_max
    out["exit_raw"] = close - prev_low_min

    return out


def generate_signals(df, donchian_n, vol_mult, vol_avg_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    prev_close = close.shift(1)
    donchian_high = prev_close.rolling(donchian_n).max()

    prev_volume = volume.shift(1)
    vol_avg = prev_volume.rolling(vol_avg_n).mean()

    exit_low = prev_close.rolling(exit_n).min()

    breakout_cond = (close > donchian_high) & (volume > vol_mult * vol_avg)
    exit_price_cond = close < exit_low

    breakout_cond = breakout_cond.fillna(False).to_numpy()
    exit_price_cond = exit_price_cond.fillna(False).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if breakout_cond[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_price_cond[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits