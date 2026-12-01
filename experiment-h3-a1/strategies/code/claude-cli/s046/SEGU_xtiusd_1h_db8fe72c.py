import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "pull_n": (5, 25, "int"),
    "pull_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 28, "int"),
    "trail_atr": (1.0, 5.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, trend_n, pull_n, pull_atr, atr_n, trail_atr):
    close = df["close"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_trend_past = sma_trend.shift(trend_n)

    atr = _atr(df, atr_n)

    roll_high = close.rolling(pull_n, min_periods=pull_n).max()
    pullback_depth = (roll_high - close) / atr.replace(0, np.nan)

    uptrend = (sma_trend > sma_trend_past) & (close > sma_trend)
    pullback_ok = pullback_depth >= pull_atr
    bounce = close > close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_past"] = sma_trend_past
    out["atr"] = atr
    out["roll_high"] = roll_high
    out["pullback_depth"] = pullback_depth
    out["uptrend"] = uptrend.astype(float)
    out["pullback_ok"] = pullback_ok.astype(float)
    out["bounce"] = bounce.astype(float)
    return out


def generate_signals(df, trend_n, pull_n, pull_atr, atr_n, trail_atr):
    close = df["close"]
    ind = indicators(df, trend_n, pull_n, pull_atr, atr_n, trail_atr)

    uptrend = ind["uptrend"] > 0.5
    pullback_ok = ind["pullback_ok"] > 0.5
    bounce = ind["bounce"] > 0.5

    entries = (uptrend & pullback_ok & bounce).fillna(False)

    atr = ind["atr"]
    sma_trend = ind["sma_trend"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1
    peak_since_entry = -np.inf
    bars_held = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    sma_arr = sma_trend.to_numpy()

    exit_flags = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_held += 1
            if close_arr[i] > peak_since_entry:
                peak_since_entry = close_arr[i]

            cur_atr = atr_arr[i]
            cur_sma = sma_arr[i]

            trail_stop_hit = False
            if not np.isnan(cur_atr):
                trail_stop_hit = close_arr[i] < (peak_since_entry - trail_atr * cur_atr)

            trend_broken = False
            if not np.isnan(cur_sma):
                trend_broken = close_arr[i] < cur_sma

            time_stop = bars_held >= 200  # placeholder, replaced below

            if trail_stop_hit or trend_broken:
                exit_flags[i] = True
                in_pos = False
                entry_idx = -1
                peak_since_entry = -np.inf
                bars_held = 0
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_idx = i
            peak_since_entry = close_arr[i]
            bars_held = 0

    exits = pd.Series(exit_flags, index=df.index)
    return entries, exits