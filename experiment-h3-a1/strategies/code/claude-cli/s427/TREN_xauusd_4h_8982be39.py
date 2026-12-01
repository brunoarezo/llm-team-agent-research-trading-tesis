import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (30, 220, "int"),
    "slope_bars": (5, 50, "int"),
    "pull_atr": (0.5, 3.5, "float"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, trend_len, slope_bars, pull_atr, max_hold):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(trend_len, min_periods=trend_len).mean()
    sma_slope = sma - sma.shift(slope_bars)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    # Máximo de cierre de las últimas trend_len barras, SIN incluir la barra
    # actual (para no usar información de la propia barra de señal como techo).
    rolling_close_max = close.shift(1).rolling(trend_len, min_periods=trend_len).max()

    pullback_depth_atr = (rolling_close_max - close) / atr

    bullish_bar = (close - open_) > 0

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_slope"] = sma_slope
    out["atr"] = atr
    out["rolling_close_max"] = rolling_close_max
    out["pullback_depth_atr"] = pullback_depth_atr
    out["bullish_bar"] = bullish_bar
    return out


def generate_signals(df, trend_len, slope_bars, pull_atr, max_hold):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_len, slope_bars, pull_atr, max_hold)
    sma = ind["sma"]
    sma_slope = ind["sma_slope"]
    rolling_close_max = ind["rolling_close_max"]
    pullback_depth_atr = ind["pullback_depth_atr"]

    valid = sma.notna() & sma_slope.notna() & rolling_close_max.notna() & pullback_depth_atr.notna()

    above_trend = close > sma
    rising_trend = sma_slope > 0
    deep_pullback = pullback_depth_atr >= pull_atr
    bullish_bar = (close - open_) > 0

    entries = valid & above_trend & rising_trend & deep_pullback & bullish_bar
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    rcm_arr = rolling_close_max.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            structure_broken = (not np.isnan(sma_arr[i])) and (close_arr[i] < sma_arr[i])
            continuation_done = (not np.isnan(target_level)) and (close_arr[i] > target_level)
            time_stop = bars_held >= max_hold

            if structure_broken or continuation_done or time_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_level = rcm_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits