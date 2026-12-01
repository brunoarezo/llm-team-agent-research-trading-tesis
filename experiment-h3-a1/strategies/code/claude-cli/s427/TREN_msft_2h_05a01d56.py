import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_window": (30, 200, "int"),
    "pullback_atr": (0.5, 3.5, "float"),
    "high_window": (10, 80, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, sma_window, pullback_atr, high_window, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_window).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()

    rolling_close_high = close.rolling(high_window).max()

    distance_atr = (rolling_close_high - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["rolling_close_high"] = rolling_close_high
    out["distance_atr"] = distance_atr
    out["pullback_threshold"] = pullback_atr
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, sma_window, pullback_atr, high_window, hold_bars):
    close = df["close"]
    ind = indicators(df, sma_window, pullback_atr, high_window, hold_bars)

    sma = ind["sma"]
    rolling_close_high = ind["rolling_close_high"]
    distance_atr = ind["distance_atr"]

    trend_ok = close > sma
    pulled_back = distance_atr >= pullback_atr

    entries = (trend_ok & pulled_back).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()
    rch_vals = rolling_close_high.to_numpy()

    for i in entry_idx:
        entry_level = rch_vals[i]
        max_j = min(n - 1, i + hold_bars)
        exit_j = max_j
        for j in range(i + 1, max_j + 1):
            below_sma = (not np.isnan(sma_vals[j])) and close_vals[j] < sma_vals[j]
            recovered = (not np.isnan(entry_level)) and close_vals[j] >= entry_level
            if below_sma or recovered:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits