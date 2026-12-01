import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (30, 150, "int"),
    "atr_period": (7, 28, "int"),
    "lookback_hi": (10, 40, "int"),
    "dip_atr_min": (0.2, 1.2, "float"),
    "dip_atr_max": (1.0, 3.0, "float"),
}


def indicators(df, trend_ma, atr_period, lookback_hi, dip_atr_min, dip_atr_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_trend = close.rolling(trend_ma, min_periods=trend_ma).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    roll_max_close_prev = close.shift(1).rolling(lookback_hi, min_periods=lookback_hi).max()

    dist_atr = (roll_max_close_prev - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["roll_max_close_prev"] = roll_max_close_prev
    out["dist_atr"] = dist_atr
    out["dip_atr_min"] = dip_atr_min
    out["dip_atr_max"] = dip_atr_max
    return out


def generate_signals(df, trend_ma, atr_period, lookback_hi, dip_atr_min, dip_atr_max):
    close = df["close"]
    ind = indicators(df, trend_ma, atr_period, lookback_hi, dip_atr_min, dip_atr_max)

    sma_trend = ind["sma_trend"]
    dist_atr = ind["dist_atr"]
    roll_max_close_prev = ind["roll_max_close_prev"]

    trend_ok = close > sma_trend
    dip_ok = (dist_atr >= dip_atr_min) & (dist_atr <= dip_atr_max)
    turn_ok = close > close.shift(1)

    entries = trend_ok & dip_ok & turn_ok
    entries = entries.fillna(False)

    valid = sma_trend.notna() & roll_max_close_prev.notna() & dist_atr.notna()
    entries = entries & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    hold_max = 60
    in_pos = False
    entry_i = -1
    target_level = np.nan
    trend_col = sma_trend.values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n):
        if in_pos:
            bars_held = i - entry_i
            cond_target = (not np.isnan(target_level)) and (close_vals[i] > target_level)
            cond_trend_break = (not np.isnan(trend_col[i])) and (close_vals[i] < trend_col[i])
            cond_time = bars_held >= hold_max
            if cond_target or cond_trend_break or cond_time:
                exits.iloc[i] = True
                in_pos = False
                target_level = np.nan
                continue

        if (not in_pos) and entries_vals[i]:
            in_pos = True
            entry_i = i
            target_level = roll_max_close_prev.iloc[i]

    return entries, exits