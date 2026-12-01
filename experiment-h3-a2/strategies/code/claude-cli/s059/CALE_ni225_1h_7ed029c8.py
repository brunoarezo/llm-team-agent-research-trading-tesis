import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, k, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    day = df.index.normalize()
    prev_day = pd.Series(day, index=df.index).shift(1)
    is_first_bar = day != prev_day

    gap = df["open"] / prev_close - 1.0

    threshold = -k * (atr / close)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["gap"] = gap
    out["threshold"] = threshold
    out["is_first_bar"] = is_first_bar.astype(float)
    out["prev_close_at_gap"] = prev_close

    return out


def generate_signals(df, atr_n, k, hold_bars):
    ind = indicators(df, atr_n, k, hold_bars)

    close = df["close"]
    gap = ind["gap"]
    threshold = ind["threshold"]
    is_first_bar = ind["is_first_bar"] > 0.5
    prev_close_at_gap = ind["prev_close_at_gap"]

    entry_cond = is_first_bar & (gap < threshold) & threshold.notna() & gap.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entry_cond.values)[0]
    n = len(df)

    for i in entry_idx:
        entries.iloc[i] = True
        gap_close_level = prev_close_at_gap.iloc[i]

        exit_i = min(i + hold_bars, n - 1)
        recovered = False
        for j in range(i + 1, exit_i + 1):
            if close.iloc[j] >= gap_close_level:
                exit_i = j
                recovered = True
                break

        exits.iloc[exit_i] = True
        if not recovered:
            pass

    return entries, exits