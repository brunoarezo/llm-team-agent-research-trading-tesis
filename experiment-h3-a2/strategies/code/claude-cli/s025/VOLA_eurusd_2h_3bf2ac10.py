import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "mult_exp": (1.0, 3.0, "float"),
    "pctl_cierre": (0.1, 0.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n_atr, mult_exp, pctl_cierre, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    close_prev = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - close_prev).abs(),
            (low - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_prev = atr.shift(1)

    rng = (high - low).replace(0, np.nan)
    pct_close = (close - low) / rng

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "atr_prev": atr_prev,
            "pct_close": pct_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, mult_exp, pctl_cierre, hold_max):
    ind = indicators(df, n_atr, mult_exp, pctl_cierre, hold_max)

    tr = ind["tr"].to_numpy()
    atr = ind["atr"].to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()
    pct_close = ind["pct_close"].to_numpy()
    high = df["high"].to_numpy()

    raw_entry = (tr > mult_exp * atr_prev) & (pct_close < pctl_cierre)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

            cond_norm = (not np.isnan(tr[i])) and (not np.isnan(atr[i])) and (tr[i] < atr[i])
            cond_break = high[i] > entry_high
            cond_hold = bars_held >= hold_max

            if cond_norm or cond_break or cond_hold:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
                continue

        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_high = high[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits