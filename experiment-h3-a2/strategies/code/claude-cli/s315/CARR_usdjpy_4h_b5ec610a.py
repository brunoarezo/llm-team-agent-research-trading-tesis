import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "pull_k": (0.5, 3.0, "float"),
    "atr_n": (7, 28, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_n, pull_k, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma_trend = close.rolling(trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Maximo de cierres en las trend_n barras previas a la actual (sin incluir la actual)
    rolling_max_close_prev = close.shift(1).rolling(trend_n).max()

    pullback = rolling_max_close_prev - close
    pullback_threshold = pull_k * atr

    up_bar = close > open_

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["rolling_max_close_prev"] = rolling_max_close_prev
    out["pullback"] = pullback
    out["pullback_threshold"] = pullback_threshold
    out["up_bar"] = up_bar.astype(float)
    return out


def generate_signals(df, trend_n, pull_k, atr_n, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_n, pull_k, atr_n, hold_max)
    sma_trend = ind["sma_trend"]
    rolling_max_close_prev = ind["rolling_max_close_prev"]
    pullback = ind["pullback"]
    pullback_threshold = ind["pullback_threshold"]

    uptrend = close > sma_trend
    pulled_back = pullback >= pullback_threshold
    resumption = close > open_

    entries = uptrend & pulled_back & resumption
    entries = entries.fillna(False)

    valid_mask = sma_trend.notna() & rolling_max_close_prev.notna() & pullback_threshold.notna()
    entries = entries & valid_mask

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    breakout_level = np.nan

    close_vals = close.values
    entries_vals = entries.values
    sma_vals = sma_trend.values
    rmax_vals = rolling_max_close_prev.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_signal = False

            if not np.isnan(breakout_level) and close_vals[i] > breakout_level:
                exit_signal = True
            if not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                breakout_level = np.nan

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            breakout_level = rmax_vals[i]

    return entries, exits