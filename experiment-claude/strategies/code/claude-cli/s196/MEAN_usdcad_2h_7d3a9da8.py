import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_frac": (0.3, 1.0, "float"),
    "vol_frac": (0.3, 1.0, "float"),
    "vol_n": (5, 30, "int"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, rango_frac, vol_frac, vol_n, ma_n, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    range_ratio = bar_range / bar_range.shift(1)

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    dist_to_ma = close - ma

    bearish = (close < open_).astype(float)
    pattern_high = high.rolling(2, min_periods=2).max()

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "vol_avg": vol_avg,
            "vol_ratio": vol_ratio,
            "ma": ma,
            "dist_to_ma": dist_to_ma,
            "bearish": bearish,
            "pattern_high": pattern_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rango_frac, vol_frac, vol_n, ma_n, hold_bars):
    open_ = df["open"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()
    n = len(df)

    ind = indicators(df, rango_frac, vol_frac, vol_n, ma_n, hold_bars)
    vol_avg = ind["vol_avg"].to_numpy()
    ma = ind["ma"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_index = -1
    pattern_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_index
            if bars_held >= 1:
                if close[i] > pattern_high or bars_held >= hold_bars:
                    exits[i] = True
                    in_position = False
            continue  # no new entry while a position is open

        if i < 2:
            continue

        i1 = i - 1
        i2 = i - 2

        if np.isnan(vol_avg[i1]) or np.isnan(ma[i1]):
            continue

        bearish1 = close[i1] < open_[i1]
        bearish2 = close[i2] < open_[i2]
        range1 = high[i1] - low[i1]
        range2 = high[i2] - low[i2]
        range_decreasing = range1 < rango_frac * range2
        vol_low = volume[i1] < vol_frac * vol_avg[i1]
        below_ma = close[i1] < ma[i1]

        if bearish1 and bearish2 and range_decreasing and vol_low and below_ma:
            entries[i] = True
            in_position = True
            entry_index = i
            pattern_high = max(high[i1], high[i2])

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s