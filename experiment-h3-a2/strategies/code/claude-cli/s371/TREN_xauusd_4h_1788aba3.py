import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ma_trend": (20, 150, "int"),
    "atr_n": (7, 30, "int"),
    "trail_mult": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, ma_trend, atr_n, trail_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    sma_trend = close.rolling(ma_trend).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["trail_mult"] = trail_mult
    return out


def generate_signals(df, donchian_n, ma_trend, atr_n, trail_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    sma_trend = close.rolling(ma_trend).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    entries_raw = (close > donchian_high) & (close > sma_trend)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = np.nan

    close_vals = close.values
    entries_raw_vals = entries_raw.values
    atr_vals = atr.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]
        a = atr_vals[i]

        if in_position:
            if not np.isnan(c) and c > running_max:
                running_max = c

            if not np.isnan(a) and not np.isnan(running_max):
                stop_level = running_max - trail_mult * a
                if c < stop_level:
                    exits_out[i] = True
                    in_position = False
                    running_max = np.nan
            continue

        if entries_raw_vals[i] and not np.isnan(c):
            entries_out[i] = True
            in_position = True
            running_max = c

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits