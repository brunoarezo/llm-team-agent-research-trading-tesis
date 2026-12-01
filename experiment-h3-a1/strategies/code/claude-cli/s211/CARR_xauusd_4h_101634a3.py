import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (30, 150, "int"),
    "lookback_n": (5, 25, "int"),
    "atr_n": (7, 28, "int"),
    "min_atr": (0.2, 1.2, "float"),
    "max_atr": (1.3, 3.5, "float"),
}


def indicators(df, sma_n, lookback_n, atr_n, min_atr, max_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Máximo de las lookback_n barras previas a la actual (sin incluir la actual)
    rolling_max_prev = high.shift(1).rolling(lookback_n, min_periods=lookback_n).max()

    pullback_depth = rolling_max_prev - close
    pullback_atr = pullback_depth / atr

    trend_up = close > sma
    bar_up = close > open_

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["rolling_max_prev"] = rolling_max_prev
    out["pullback_depth"] = pullback_depth
    out["pullback_atr"] = pullback_atr
    out["trend_up"] = trend_up.astype(float)
    out["bar_up"] = bar_up.astype(float)
    out["min_atr_level"] = min_atr
    out["max_atr_level"] = max_atr
    return out


def generate_signals(df, sma_n, lookback_n, atr_n, min_atr, max_atr):
    ind = indicators(df, sma_n, lookback_n, atr_n, min_atr, max_atr)

    close = df["close"]
    high = df["high"]

    trend_ok = ind["trend_up"] > 0.5
    bar_ok = ind["bar_up"] > 0.5
    pullback_ok = (ind["pullback_atr"] >= min_atr) & (ind["pullback_atr"] <= max_atr)

    valid = ind["sma"].notna() & ind["atr"].notna() & ind["rolling_max_prev"].notna()

    entries = trend_ok & pullback_ok & bar_ok & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    hold_bars = max(int(lookback_n), 1) * 2  # horizonte de salida ligado a lookback_n, cambia con el parámetro
    in_position = False
    entry_idx = -1
    entry_target = np.nan

    idx = df.index
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = ind["sma"].to_numpy()
    rolling_max_prev_arr = ind["rolling_max_prev"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(entry_target)) and close_arr[i] > entry_target
            emergency = (not np.isnan(sma_arr[i])) and close_arr[i] < sma_arr[i]
            timed_out = bars_held >= hold_bars
            if hit_target or emergency or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_target = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_target = rolling_max_prev_arr[i]

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits