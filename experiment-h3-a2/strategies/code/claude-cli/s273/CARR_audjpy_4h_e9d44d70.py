import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (10, 60, "int"),
    "n_pendiente": (3, 20, "int"),
    "k_retro": (0.3, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "n_hold": (5, 40, "int"),
}


def indicators(df, n_tendencia, n_pendiente, k_retro, n_atr, n_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    sma_prev = sma.shift(n_pendiente)
    sma_slope = sma - sma_prev

    prev_close = close.shift(1)
    prev2_close = close.shift(2)
    two_down = (close < prev_close) & (prev_close < prev2_close)

    rolling_high = high.rolling(n_tendencia, min_periods=n_tendencia).max()

    prev_close_ = close.shift(1)
    prev_low_ = low.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_).abs(),
            (low - prev_close_).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    pullback_depth = rolling_high - close

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_slope"] = sma_slope
    out["two_down"] = two_down.astype(float)
    out["rolling_high"] = rolling_high
    out["atr"] = atr
    out["pullback_depth"] = pullback_depth
    out["pullback_limit"] = k_retro * atr
    return out


def generate_signals(df, n_tendencia, n_pendiente, k_retro, n_atr, n_hold):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, n_tendencia, n_pendiente, k_retro, n_atr, n_hold)

    trend_up = (close > ind["sma"]) & (ind["sma_slope"] > 0)
    two_down = ind["two_down"] > 0.5
    shallow = ind["pullback_depth"] < ind["pullback_limit"]

    valid = ind["sma"].notna() & ind["atr"].notna()

    entries = trend_up & two_down & shallow & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    sma_vals = ind["sma"].to_numpy()
    entries_vals = entries.to_numpy()

    in_position = False
    entry_idx = -1
    entry_bar_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            structure_break = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            recovered = close_vals[i] > entry_bar_high
            timed_out = bars_held >= n_hold

            if recovered or structure_break or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_high = np.nan
            continue

        if entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_bar_high = high_vals[i]

    return entries, exits