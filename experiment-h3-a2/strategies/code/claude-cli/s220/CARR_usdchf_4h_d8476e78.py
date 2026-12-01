import pandas as pd
import numpy as np

PARAM_SPACE = {
    "L": (10, 60, "int"),
    "S": (5, 30, "int"),
    "k": (1.0, 4.0, "float"),
    "atr_n": (7, 28, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, L, S, k, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_L = close.rolling(window=L, min_periods=L).mean()
    sma_L_prev_S = sma_L.shift(S)
    slope = sma_L - sma_L_prev_S

    bar_return = close.pct_change()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    above_sma = close > sma_L
    positive_slope = slope > 0

    out = pd.DataFrame(index=df.index)
    out["sma_L"] = sma_L
    out["sma_L_prev_S"] = sma_L_prev_S
    out["slope"] = slope
    out["bar_return"] = bar_return
    out["atr"] = atr
    out["above_sma"] = above_sma
    out["positive_slope"] = positive_slope
    return out


def generate_signals(df, L, S, k, atr_n, hold_max):
    ind = indicators(df, L, S, k, atr_n, hold_max)
    close = df["close"]

    sma_L = ind["sma_L"]
    above_sma = ind["above_sma"]
    positive_slope = ind["positive_slope"]
    bar_return = ind["bar_return"]
    atr = ind["atr"]

    raw_entry = (
        above_sma
        & positive_slope
        & (bar_return < 0)
        & sma_L.notna()
        & ind["sma_L_prev_S"].notna()
        & atr.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    close_vals = close.values
    sma_vals = sma_L.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            price = close_vals[i]
            sma_now = sma_vals[i]

            cross_below = (not np.isnan(sma_now)) and (price < sma_now)
            target_hit = (not np.isnan(entry_atr)) and (
                price >= entry_price + k * entry_atr
            )
            time_stop = bars_in_trade >= hold_max

            if cross_below or target_hit or time_stop:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits