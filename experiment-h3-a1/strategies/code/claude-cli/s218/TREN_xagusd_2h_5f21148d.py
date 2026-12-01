import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_lookback": (20, 60, "int"),
    "r_min": (0.005, 0.05, "float"),
    "hold_bars": (10, 30, "int"),
}


def indicators(df, n_lookback, r_min, hold_bars):
    close = df["close"]
    cum_return = np.log(close / close.shift(n_lookback))
    return pd.DataFrame(
        {
            "cum_return": cum_return,
            "r_min": r_min,
        },
        index=df.index,
    )


def generate_signals(df, n_lookback, r_min, hold_bars):
    close = df["close"]

    cum_return = np.log(close / close.shift(n_lookback))
    raw_entry = (cum_return > r_min).fillna(False).to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= hold_bars:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits