import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (30, 120, "int"),
    "n_pull": (2, 8, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_fast, n_slow, n_pull, hold_max):
    close = df["close"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()

    pull_return = close / close.shift(n_pull) - 1.0

    below_fast = (close < sma_fast).astype(float)
    above_slow = (close > sma_slow).astype(float)
    pullback_neg = (pull_return < 0).astype(float)

    out = pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "pull_return": pull_return,
            "below_fast": below_fast,
            "above_slow": above_slow,
            "pullback_neg": pullback_neg,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_fast, n_slow, n_pull, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_fast, n_slow, n_pull, hold_max)

    carry_ok = (close < ind["sma_fast"]) & (close > ind["sma_slow"])
    pullback_ok = ind["pull_return"] < 0

    setup = carry_ok & pullback_ok
    setup = setup.fillna(False)

    valid = (
        ind["sma_fast"].notna()
        & ind["sma_slow"].notna()
        & ind["pull_return"].notna()
    )
    setup = setup & valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_fast_vals = ind["sma_fast"].values
    setup_vals = setup.values

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_signal = False
            if not np.isnan(sma_fast_vals[i]) and close_vals[i] > sma_fast_vals[i]:
                exit_signal = True
            if bars_in_trade >= hold_max:
                exit_signal = True
            if exit_signal:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if i > 0 and setup_vals[i - 1]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits