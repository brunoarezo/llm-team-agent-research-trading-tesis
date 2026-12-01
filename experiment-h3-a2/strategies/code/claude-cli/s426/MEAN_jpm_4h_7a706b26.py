import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_mult": (0.1, 1.0, "float"),
    "atr_n": (5, 50, "int"),
    "close_pos": (0.3, 0.8, "float"),
    "max_hold": (1, 8, "int"),
}


def indicators(df, gap_mult, atr_n, close_pos, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    gap_threshold = prev_close - gap_mult * atr
    gap_down = df["open"] - gap_threshold

    rng = (high - low).replace(0, np.nan)
    bar_close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_close"] = prev_close
    out["gap_threshold"] = gap_threshold
    out["gap_down"] = gap_down
    out["bar_close_pos"] = bar_close_pos
    return out


def generate_signals(df, gap_mult, atr_n, close_pos, max_hold):
    ind = indicators(df, gap_mult, atr_n, close_pos, max_hold)

    open_ = df["open"]
    close = df["close"]
    prev_close = ind["prev_close"]
    gap_threshold = ind["gap_threshold"]
    bar_close_pos = ind["bar_close_pos"]

    gap_down_significant = open_ < gap_threshold
    no_follow_through = bar_close_pos > close_pos

    signal_bar = gap_down_significant & no_follow_through & gap_threshold.notna() & bar_close_pos.notna()

    # Entrada en la apertura de la barra siguiente (t+1)
    entries = signal_bar.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    prev_close_vals = prev_close.to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        gap_close_level = prev_close_vals[i - 1] if i - 1 >= 0 else np.nan
        if np.isnan(gap_close_level):
            continue
        limit = min(i + max_hold, n - 1)
        exit_pos = limit
        for j in range(i, limit + 1):
            if close_vals[j] >= gap_close_level:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits