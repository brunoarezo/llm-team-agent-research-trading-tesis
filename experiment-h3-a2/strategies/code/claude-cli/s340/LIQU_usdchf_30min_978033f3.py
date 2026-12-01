import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (5, 30, "int"),
    "mecha_frac": (0.3, 0.8, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, lookback_bars, mecha_frac, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    open_ = df["open"]

    prior_min = low.shift(1).rolling(lookback_bars).min()
    prior_max = high.shift(1).rolling(lookback_bars).max()

    bar_range = (high - low).replace(0, np.nan)
    lower_wick = (np.minimum(open_, close) - low)
    lower_wick_frac = lower_wick / bar_range

    sweep = (low < prior_min) & (close > prior_min)

    out = pd.DataFrame(index=df.index)
    out["prior_min"] = prior_min
    out["prior_max"] = prior_max
    out["lower_wick_frac"] = lower_wick_frac
    out["sweep"] = sweep.astype(float)

    return out


def generate_signals(df, lookback_bars, mecha_frac, hold_bars):
    ind = indicators(df, lookback_bars, mecha_frac, hold_bars)

    entries = (
        (ind["sweep"] == 1.0)
        & (ind["lower_wick_frac"] >= mecha_frac)
        & ind["prior_min"].notna()
    ).fillna(False)

    entry_idx = np.where(entries.values)[0]
    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    prior_max = ind["prior_max"].values

    for i in entry_idx:
        target_max = prior_max[i]
        exit_pos = min(i + hold_bars, n - 1)

        if not np.isnan(target_max):
            for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
                if close[j] > target_max:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits