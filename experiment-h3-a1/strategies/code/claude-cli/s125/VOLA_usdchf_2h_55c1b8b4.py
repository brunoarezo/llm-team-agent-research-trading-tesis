import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sq_n": (5, 40, "int"),
    "hist_n": (50, 300, "int"),
    "sq_pct": (5.0, 40.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, sq_n, hist_n, sq_pct, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_high = high.rolling(window=sq_n, min_periods=sq_n).max()
    roll_low = low.rolling(window=sq_n, min_periods=sq_n).min()
    nr = (roll_high - roll_low) / close
    nr_rank = nr.rolling(window=hist_n, min_periods=hist_n).rank(pct=True)
    sma = close.rolling(window=sq_n, min_periods=sq_n).mean()
    compression = (nr_rank <= (sq_pct / 100.0)).astype(float)

    out = pd.DataFrame(
        {
            "roll_high": roll_high,
            "roll_low": roll_low,
            "nr": nr,
            "nr_rank": nr_rank,
            "sma": sma,
            "compression": compression,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sq_n, hist_n, sq_pct, hold_max):
    ind = indicators(df, sq_n, hist_n, sq_pct, hold_max)

    roll_high = ind["roll_high"]
    sma = ind["sma"]
    compression = ind["compression"] > 0.5
    close = df["close"]

    prev_compression = compression.shift(1).fillna(False)
    prev_roll_high = roll_high.shift(1)

    raw_entry = (prev_compression & (close > prev_roll_high)).fillna(False)

    n = len(df)
    raw_entry_vals = raw_entry.to_numpy()
    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                bars_held = 0
                entries_arr[i] = True
        else:
            bars_held += 1
            sma_i = sma_vals[i]
            ma_exit = (not np.isnan(sma_i)) and (close_vals[i] < sma_i)
            time_exit = bars_held >= hold_max
            if ma_exit or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits