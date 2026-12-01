import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "trend_n": (20, 100, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, don_n, trend_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(don_n).max().shift(1)
    sma_trend = close.rolling(trend_n).mean()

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
    out["atr_mult_val"] = atr * atr_mult
    return out


def generate_signals(df, don_n, trend_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(don_n).max().shift(1)
    sma_trend = close.rolling(trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    entries = (close > donchian_high) & (close > sma_trend)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    running_max = np.nan

    close_vals = close.values
    sma_vals = sma_trend.values
    atr_vals = atr.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                running_max = close_vals[i]
        else:
            if close_vals[i] > running_max:
                running_max = close_vals[i]

            atr_i = atr_vals[i]
            sma_i = sma_vals[i]

            stop_hit = False
            if not np.isnan(atr_i):
                trailing_stop = running_max - atr_mult * atr_i
                if close_vals[i] < trailing_stop:
                    stop_hit = True
            trend_lost = (not np.isnan(sma_i)) and (close_vals[i] < sma_i)

            if stop_hit or trend_lost:
                exits_vals[i] = True
                in_position = False
                running_max = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits