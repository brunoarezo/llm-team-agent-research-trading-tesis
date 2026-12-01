import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_n": (20, 120, "int"),
    "pullback_bars": (2, 12, "int"),
    "hold_bars": (3, 20, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, slow_n, pullback_bars, hold_bars, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(slow_n).mean()

    pullback_return = close - close.shift(pullback_bars)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    bar_down = close < df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["pullback_return"] = pullback_return
    out["atr14"] = atr14
    out["bar_down"] = bar_down.astype(float)
    out["uptrend"] = (close > sma_slow).astype(float)
    return out


def generate_signals(df, slow_n, pullback_bars, hold_bars, atr_mult):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(slow_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    uptrend = close > sma_slow
    pullback = close < close.shift(pullback_bars)
    bar_down = close < open_

    entries = (uptrend & pullback & bar_down).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    below_sma = close < sma_slow
    below_sma_2bars = below_sma & below_sma.shift(1).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    atr_vals = atr14.to_numpy()
    below_sma_2bars_vals = below_sma_2bars.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        if np.isnan(entry_atr):
            target = np.inf
        else:
            target = entry_price + atr_mult * entry_atr

        time_exit_idx = min(i + hold_bars, n - 1)

        exit_pos = time_exit_idx
        for j in range(i + 1, time_exit_idx + 1):
            if close_vals[j] > target:
                exit_pos = j
                break
            if below_sma_2bars_vals[j]:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits