import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sweep_n": (10, 40, "int"),
    "recovery_frac": (0.4, 0.9, "float"),
    "tp_atr": (0.5, 4.0, "float"),
    "hold_bars": (5, 60, "int"),
    "atr_period": (7, 28, "int"),
}


def indicators(df, sweep_n, recovery_frac, tp_atr, hold_bars, atr_period):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    prior_min_low = low.shift(1).rolling(window=sweep_n, min_periods=sweep_n).min()

    bar_range = (high - low).replace(0, np.nan)
    recovery_ratio = (close - low) / bar_range

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    swept_below = low < prior_min_low
    recovered_above = close > prior_min_low

    out = pd.DataFrame(index=df.index)
    out["prior_min_low"] = prior_min_low
    out["recovery_ratio"] = recovery_ratio
    out["atr"] = atr
    out["swept_below"] = swept_below.astype(float)
    out["recovered_above"] = recovered_above.astype(float)
    return out


def generate_signals(df, sweep_n, recovery_frac, tp_atr, hold_bars, atr_period):
    ind = indicators(df, sweep_n, recovery_frac, tp_atr, hold_bars, atr_period)
    close = df["close"]
    low = df["low"]

    entries = (
        (ind["swept_below"] > 0.5)
        & (ind["recovered_above"] > 0.5)
        & (ind["recovery_ratio"] > recovery_frac)
        & ind["prior_min_low"].notna()
        & ind["atr"].notna()
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = ind["atr"].to_numpy()

    in_position = False
    position_end = -1

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                entry_price = close_vals[i]
                entry_low = low_vals[i]
                target = entry_price + tp_atr * atr_vals[i]
                in_position = True
                bars_held = 0
                exit_j = None
                j = i + 1
                while j < n:
                    bars_held += 1
                    if close_vals[j] >= target:
                        exit_j = j
                        break
                    if close_vals[j] < entry_low:
                        exit_j = j
                        break
                    if bars_held >= hold_bars:
                        exit_j = j
                        break
                    j += 1
                if exit_j is None:
                    exit_j = n - 1
                exits.iloc[exit_j] = True
                position_end = exit_j
                in_position = False
        # skip bars already consumed by an active trade window
        if in_position is False and position_end >= i:
            continue

    return entries, exits