import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 150, "int"),
    "n_rango": (5, 40, "int"),
    "rango_mult": (0.4, 1.2, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_media, n_rango, rango_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n_media, min_periods=n_media).mean()

    bar_range = high - low
    avg_range = bar_range.rolling(n_rango, min_periods=n_rango).mean().shift(1)

    range_threshold = avg_range * rango_mult

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["bar_range"] = bar_range
    out["avg_range_prev"] = avg_range
    out["range_threshold"] = range_threshold
    out["carry_regime"] = close > sma
    out["contracted"] = bar_range < range_threshold
    out["close_up"] = close > close.shift(1)

    return out


def generate_signals(df, n_media, n_rango, rango_mult, hold_max):
    ind = indicators(df, n_media, n_rango, rango_mult, hold_max)

    carry_regime = ind["carry_regime"].fillna(False)
    contracted = ind["contracted"].fillna(False)
    close_up = ind["close_up"].fillna(False)

    entries = carry_regime & contracted & close_up

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    regime_arr = carry_regime.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            regime_end = not regime_arr[i]
            time_out = bars_in_trade >= hold_max
            if regime_end or time_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits