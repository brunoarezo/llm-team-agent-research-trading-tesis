import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (5, 20, "int"),
    "n_atr": (7, 30, "int"),
    "k": (1.0, 4.0, "float"),
    "wick_frac": (0.3, 0.7, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, n_ret, n_atr, k, wick_frac, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    desplaz = (close - close.shift(n_ret)) / atr

    bar_range = (high - low).replace(0, np.nan)
    lower_wick_ratio = (close - low) / bar_range

    sma_exit = close.rolling(window=n_ret * 2, min_periods=n_ret * 2).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["desplaz"] = desplaz
    out["lower_wick_ratio"] = lower_wick_ratio
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, n_ret, n_atr, k, wick_frac, hold_bars):
    ind = indicators(df, n_ret, n_atr, k, wick_frac, hold_bars)
    close = df["close"]

    desplaz = ind["desplaz"]
    lower_wick_ratio = ind["lower_wick_ratio"]
    sma_exit = ind["sma_exit"]

    valid = desplaz.notna() & lower_wick_ratio.notna() & sma_exit.notna()

    entries = valid & (desplaz < -k) & (lower_wick_ratio > wick_frac)
    entries = entries.fillna(False)

    exit_mean_revert = valid & (close > sma_exit)
    exit_mean_revert = exit_mean_revert.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    exit_mr_arr = exit_mean_revert.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if exit_mr_arr[i] or bars_in_position >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits