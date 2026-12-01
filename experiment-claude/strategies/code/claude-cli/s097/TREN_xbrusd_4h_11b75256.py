import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_ma": (50, 250, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, trend_ma, atr_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(donchian_n).max().shift(1)

    trend_sma = close.rolling(trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["trend_sma"] = trend_sma
    out["atr"] = atr
    out["atr_mult"] = atr_mult
    return out


def generate_signals(df, donchian_n, trend_ma, atr_n, atr_mult):
    close = df["close"]
    ind = indicators(df, donchian_n, trend_ma, atr_n, atr_mult)

    donchian_high = ind["donchian_high"]
    trend_sma = ind["trend_sma"]
    atr = ind["atr"]

    breakout = close > donchian_high
    above_trend = close > trend_sma

    entries = (breakout & above_trend).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_since_entry = np.nan
    close_vals = close.values
    trend_vals = trend_sma.values
    atr_vals = atr.values
    atr_mult_val = atr_mult
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]

        if in_position:
            if c > highest_since_entry or np.isnan(highest_since_entry):
                highest_since_entry = c

            trailing_stop = highest_since_entry - atr_mult_val * atr_vals[i]
            lost_trend = (not np.isnan(trend_vals[i])) and (c < trend_vals[i])
            lost_trailing = (not np.isnan(trailing_stop)) and (c < trailing_stop)

            if lost_trend or lost_trailing:
                exits_vals[i] = True
                in_position = False
                highest_since_entry = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            highest_since_entry = c

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits