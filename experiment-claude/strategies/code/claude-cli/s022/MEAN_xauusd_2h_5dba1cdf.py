import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (40, 100, "int"),
    "k_atr": (1.5, 3.0, "float"),
    "atr_period": (10, 30, "int"),
    "hold_bars": (10, 30, "int"),
}


def indicators(df, n_ma, k_atr, atr_period, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    dist_atr = (sma - close) / atr.replace(0, np.nan)

    bar_range = (high - low).replace(0, np.nan)
    bar_pos = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "dist_atr": dist_atr,
            "bar_pos": bar_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, k_atr, atr_period, hold_bars):
    ind = indicators(df, n_ma, k_atr, atr_period, hold_bars)

    sma = ind["sma"]
    dist_atr = ind["dist_atr"]
    bar_pos = ind["bar_pos"]
    close = df["close"]

    entry_cond = (
        dist_atr.notna()
        & bar_pos.notna()
        & (dist_atr >= k_atr)
        & (bar_pos > (1.0 / 3.0))
    )

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_cond_vals = entry_cond.values
    close_vals = close.values
    sma_vals = sma.values
    sma_notna_vals = sma.notna().values

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            back_above_ma = sma_notna_vals[i] and (close_vals[i] > sma_vals[i])
            time_stop = bars_held >= hold_bars
            if back_above_ma or time_stop:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits