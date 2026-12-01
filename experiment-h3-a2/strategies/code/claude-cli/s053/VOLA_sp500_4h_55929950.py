import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 40, "int"),
    "expansion_mult": (1.2, 3.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, atr_n, expansion_mult, hold_bars):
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

    atr_avg = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)
    rolling_min_low = low.rolling(window=atr_n, min_periods=atr_n).min().shift(1)

    expansion_ratio = tr / atr_avg
    is_bearish_bar = close < df["open"]
    new_low_made = low <= rolling_min_low

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_avg"] = atr_avg
    out["expansion_ratio"] = expansion_ratio
    out["rolling_min_low"] = rolling_min_low
    out["is_bearish_bar"] = is_bearish_bar.astype(float)
    out["new_low_made"] = new_low_made.astype(float)
    return out


def generate_signals(df, atr_n, expansion_mult, hold_bars):
    ind = indicators(df, atr_n, expansion_mult, hold_bars)

    expansion_ok = ind["expansion_ratio"] > expansion_mult
    bearish_ok = ind["is_bearish_bar"].astype(bool)
    no_new_low_ok = ~ind["new_low_made"].astype(bool)
    valid_data = ind["atr_avg"].notna()

    entries = expansion_ok & bearish_ok & no_new_low_ok & valid_data
    entries = entries.fillna(False)

    entry_high = df["high"].where(entries)
    entry_high_ffill = entry_high.ffill()

    n = len(df)
    entry_idx = np.where(entries.to_numpy())[0]

    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    high_vals = df["high"].to_numpy()

    for idx in entry_idx:
        target_high = high_vals[idx]
        time_exit_idx = idx + hold_bars
        exit_pos = None
        limit = min(time_exit_idx, n - 1)
        for j in range(idx + 1, limit + 1):
            if close_vals[j] > target_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = time_exit_idx
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits