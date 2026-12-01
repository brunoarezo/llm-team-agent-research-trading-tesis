import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "act_n": (5, 60, "int"),
    "act_q": (0.05, 0.45, "float"),
    "ma_n": (5, 60, "int"),
    "hold_bars": (1, 15, "int"),
}


def _hourly_rolling_quantile(series, hours, window, q):
    result = pd.Series(np.nan, index=series.index, dtype=float)
    min_p = max(3, window // 2)
    for h in pd.unique(hours):
        mask = (hours == h)
        sub = series.loc[mask]
        shifted = sub.shift(1)
        q_roll = shifted.rolling(window, min_periods=min_p).quantile(q)
        result.loc[sub.index] = q_roll.values
    return result


def indicators(df, act_n, act_q, ma_n, hold_bars):
    hours = df.index.hour
    sma = df["close"].rolling(ma_n, min_periods=ma_n).mean()
    hourly_threshold = _hourly_rolling_quantile(df["volume"], hours, act_n, act_q)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["hourly_threshold"] = hourly_threshold
    out["volume_tick"] = df["volume"]
    out["activity_ratio"] = df["volume"] / hourly_threshold
    return out


def generate_signals(df, act_n, act_q, ma_n, hold_bars):
    ind = indicators(df, act_n, act_q, ma_n, hold_bars)

    low_activity = df["volume"] < ind["hourly_threshold"]
    high_activity = df["volume"] > ind["hourly_threshold"]
    uptrend = df["close"] > ind["sma"]

    entries = (low_activity & uptrend).fillna(False)
    entries = entries & ind["hourly_threshold"].notna() & ind["sma"].notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]
    timed_exit_positions = entry_positions + hold_bars
    timed_exit_positions = timed_exit_positions[timed_exit_positions < n]
    exits.iloc[timed_exit_positions] = True

    liquidity_back = high_activity.fillna(False)
    exits = exits | liquidity_back

    return entries, exits