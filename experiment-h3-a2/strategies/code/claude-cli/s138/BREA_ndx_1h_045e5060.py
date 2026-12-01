import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_n": (5, 30, "int"),
    "squeeze_k": (0.4, 0.95, "float"),
    "trend_n": (100, 300, "int"),
    "stop_k": (0.5, 3.0, "float"),
    "max_hold": (10, 80, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, squeeze_n, squeeze_k, trend_n, stop_k, max_hold):
    atr_short = _atr(df, squeeze_n)
    atr_long = _atr(df, 100)
    is_squeeze = atr_short < (squeeze_k * atr_long)

    # Máximo de las squeeze_n barras PREVIAS (excluye la barra actual)
    prior_high = df["high"].shift(1).rolling(squeeze_n, min_periods=squeeze_n).max()

    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["is_squeeze"] = is_squeeze
    out["is_squeeze_prev"] = is_squeeze.shift(1)
    out["prior_high"] = prior_high
    out["sma_trend"] = sma_trend
    out["breakout_level"] = prior_high
    return out


def generate_signals(df, squeeze_n, squeeze_k, trend_n, stop_k, max_hold):
    ind = indicators(df, squeeze_n, squeeze_k, trend_n, stop_k, max_hold)

    close = df["close"]

    was_squeeze = ind["is_squeeze_prev"].fillna(False)
    broke_high = close > ind["prior_high"]
    above_trend = close > ind["sma_trend"]

    entries = (was_squeeze & broke_high & above_trend).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    breakout_level = ind["breakout_level"].to_numpy()
    atr_short = ind["atr_short"].to_numpy()
    close_arr = close.to_numpy()
    low_arr = df["low"].to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_idx = -1
    stop_level = np.nan
    bars_held = 0

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            trail_window_low = low_arr[max(0, i - squeeze_n): i]
            trail_stop_hit = False
            if trail_window_low.size > 0:
                trail_stop_hit = close_arr[i] < np.min(trail_window_low)

            invalidation_hit = (
                not np.isnan(stop_level) and close_arr[i] < stop_level
            )

            time_stop_hit = bars_held >= max_hold

            if trail_stop_hit or invalidation_hit or time_stop_hit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan
                bars_held = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            bars_held = 0
            level = breakout_level[i]
            atr_v = atr_short[i]
            if not np.isnan(level) and not np.isnan(atr_v):
                stop_level = level - stop_k * atr_v
            else:
                stop_level = np.nan

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries.fillna(False)

    return entries, exits