import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_bars": (10, 100, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "floor_buffer": (0.0, 0.02, "float"),
}


def indicators(df, range_bars, vol_mult, floor_buffer):
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    rolling_high = prev_close.rolling(window=range_bars, min_periods=range_bars).max()

    prev_volume = volume.shift(1)
    avg_volume = prev_volume.rolling(window=range_bars, min_periods=range_bars).mean()

    breakout_level = rolling_high
    vol_ratio = volume / avg_volume

    out = pd.DataFrame(index=df.index)
    out["breakout_level"] = breakout_level
    out["avg_volume"] = avg_volume
    out["vol_ratio"] = vol_ratio
    out["close"] = close
    return out


def generate_signals(df, range_bars, vol_mult, floor_buffer):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    prev_close = close.shift(1)
    rolling_high = prev_close.rolling(window=range_bars, min_periods=range_bars).max()

    prev_volume = volume.shift(1)
    avg_volume = prev_volume.rolling(window=range_bars, min_periods=range_bars).mean()

    breakout_raw = (close > rolling_high) & (volume > vol_mult * avg_volume)
    breakout_raw = breakout_raw.fillna(False)

    close_vals = close.values
    high_vals = rolling_high.values
    breakout_vals = breakout_raw.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    floor_level = np.nan

    for i in range(n):
        c = close_vals[i]
        h = high_vals[i]

        if in_position:
            # Ratchet: if the rolling high (structural level) exceeds current floor, raise it.
            if not np.isnan(h) and h > floor_level:
                floor_level = h

            threshold = floor_level * (1.0 - floor_buffer)
            if c < threshold:
                exits[i] = True
                in_position = False
                floor_level = np.nan
        else:
            if breakout_vals[i]:
                entries[i] = True
                in_position = True
                floor_level = h

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s