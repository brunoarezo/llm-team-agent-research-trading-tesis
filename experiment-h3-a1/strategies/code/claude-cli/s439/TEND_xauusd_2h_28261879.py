import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_len": (60, 280, "int"),
    "pb_bars": (3, 15, "int"),
    "target_atr": (0.5, 2.5, "float"),
    "stop_atr": (1.5, 5.0, "float"),
    "max_hold": (8, 60, "int"),
}


def indicators(df, trend_len, pb_bars, target_atr, stop_atr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()
    slope_lag = max(int(trend_len / 4), 1)
    sma_trend_lag = sma_trend.shift(slope_lag)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr48 = tr.rolling(48).mean()

    rolling_min_close = close.rolling(pb_bars).min()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_lag"] = sma_trend_lag
    out["atr48"] = atr48
    out["rolling_min_close"] = rolling_min_close
    out["close"] = close
    return out


def generate_signals(df, trend_len, pb_bars, target_atr, stop_atr, max_hold):
    ind = indicators(df, trend_len, pb_bars, target_atr, stop_atr, max_hold)

    close = df["close"]
    sma_trend = ind["sma_trend"]
    sma_trend_lag = ind["sma_trend_lag"]
    atr48 = ind["atr48"]
    rolling_min_close = ind["rolling_min_close"]

    uptrend = (close > sma_trend) & (sma_trend > sma_trend_lag)
    is_local_min = close <= rolling_min_close

    raw_entry = uptrend & is_local_min & sma_trend.notna() & sma_trend_lag.notna() & atr48.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    target_price = np.nan
    stop_price = np.nan

    close_vals = close.values
    atr_vals = atr48.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_vals[i] >= target_price
            hit_stop = close_vals[i] < stop_price
            hit_time = bars_held >= max_hold

            if hit_target or hit_stop or hit_time:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                target_price = np.nan
                stop_price = np.nan
            continue

        if raw_entry_vals[i]:
            atr_i = atr_vals[i]
            if not np.isnan(atr_i) and atr_i > 0:
                entries.iat[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
                target_price = entry_price + target_atr * atr_i
                stop_price = entry_price - stop_atr * atr_i

    return entries, exits