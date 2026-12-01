import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_n": (10, 60, "int"),
    "mom_n": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, breakout_n, mom_n, atr_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    highest_prior = high.shift(1).rolling(breakout_n).max()
    momentum = close.pct_change(mom_n)

    out = pd.DataFrame(index=df.index)
    out["highest_prior"] = highest_prior
    out["momentum"] = momentum
    out["true_range"] = tr
    out["atr"] = atr
    out["chandelier_level"] = out["atr"] * atr_mult
    return out


def generate_signals(df, breakout_n, mom_n, atr_n, atr_mult):
    ind = indicators(df, breakout_n, mom_n, atr_n, atr_mult)

    close = df["close"].to_numpy(copy=True)
    highest_prior = ind["highest_prior"].to_numpy(copy=True)
    momentum = ind["momentum"].to_numpy(copy=True)
    atr = ind["atr"].to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    highest_close_since_entry = -np.inf

    for i in range(n):
        c = close[i]
        hp = highest_prior[i]
        mom = momentum[i]
        a = atr[i]

        if not in_position:
            if not np.isnan(hp) and not np.isnan(mom):
                if c > hp and mom > 0:
                    entries[i] = True
                    in_position = True
                    highest_close_since_entry = c
        else:
            if c > highest_close_since_entry:
                highest_close_since_entry = c

            stop_triggered = False
            if not np.isnan(a):
                chandelier_stop = highest_close_since_entry - atr_mult * a
                if c < chandelier_stop:
                    stop_triggered = True

            mom_exit = (not np.isnan(mom)) and (mom < 0)

            if stop_triggered or mom_exit:
                exits[i] = True
                in_position = False
                highest_close_since_entry = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s