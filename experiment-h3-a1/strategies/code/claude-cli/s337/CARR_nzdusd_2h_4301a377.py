import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (40, 120, "int"),
    "ma_corto": (5, 20, "int"),
    "lookback": (5, 25, "int"),
    "pull_bars": (2, 10, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_largo, ma_corto, lookback, pull_bars, hold_max):
    close = df["close"]

    ma_largo_series = close.rolling(ma_largo).mean()
    ma_corto_series = close.rolling(ma_corto).mean()
    ma_largo_prev = ma_largo_series.shift(lookback)
    ma_slope = ma_largo_series - ma_largo_prev

    close_pull = close.shift(pull_bars)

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
    atr = tr.rolling(ma_corto).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_largo"] = ma_largo_series
    out["ma_corto"] = ma_corto_series
    out["ma_slope"] = ma_slope
    out["close_pull"] = close_pull
    out["atr"] = atr
    out["dist_to_ma_largo"] = close - ma_largo_series
    return out


def generate_signals(df, ma_largo, ma_corto, lookback, pull_bars, hold_max):
    close = df["close"]
    ind = indicators(df, ma_largo, ma_corto, lookback, pull_bars, hold_max)

    ma_largo_series = ind["ma_largo"]
    ma_corto_series = ind["ma_corto"]
    ma_slope = ind["ma_slope"]
    close_pull = ind["close_pull"]
    atr = ind["atr"]

    trend_active = close > ma_largo_series
    slope_positive = ma_slope > 0
    pullback = (close < close_pull) | (close < ma_corto_series)

    entries = trend_active & slope_positive & pullback
    entries = entries.fillna(False)

    below_ma_largo = close < ma_largo_series

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    entries_arr = entries.to_numpy()
    below_arr = below_ma_largo.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            atr_target_hit = False
            if not np.isnan(entry_atr) and entry_atr > 0:
                atr_target_hit = close_arr[i] >= entry_price + 2.0 * entry_atr

            exit_now = bool(below_arr[i]) or (bars_held >= hold_max) or atr_target_hit

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    return entries, exits