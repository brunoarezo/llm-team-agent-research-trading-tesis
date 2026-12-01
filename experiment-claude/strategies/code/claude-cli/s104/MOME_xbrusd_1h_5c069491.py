import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "pullback_n": (3, 15, "int"),
    "resume_n": (2, 6, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, trend_n, pullback_n, resume_n, hold_bars):
    close = df["close"]

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    swing_n = max(int(trend_n / 4), 2)
    recent_high = close.rolling(swing_n, min_periods=swing_n).max()

    pullback_high_ago = close.shift(pullback_n)
    pullback_low = close.rolling(pullback_n, min_periods=pullback_n).min()

    resume_high = close.shift(1).rolling(resume_n, min_periods=resume_n).max()

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["recent_high"] = recent_high
    out["pullback_high_ago"] = pullback_high_ago
    out["pullback_low"] = pullback_low
    out["resume_high"] = resume_high
    out["close"] = close
    return out


def generate_signals(df, trend_n, pullback_n, resume_n, hold_bars):
    close = df["close"]
    ind = indicators(df, trend_n, pullback_n, resume_n, hold_bars)

    swing_n = max(int(trend_n / 4), 2)

    uptrend = close > ind["trend_ma"]
    was_swing_high = ind["pullback_high_ago"] >= ind["recent_high"].shift(pullback_n)
    below_swing_high = close < ind["pullback_high_ago"]
    above_trend_ma = close > ind["trend_ma"]
    resumption = close > ind["resume_high"]

    entries = (
        uptrend
        & was_swing_high
        & below_swing_high
        & above_trend_ma
        & resumption
    ).fillna(False)

    stop_level = ind["pullback_low"]
    stop_hit = (close < stop_level).fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    stop_arr = stop_hit.to_numpy()
    exit_arr = np.zeros(n, dtype=bool)

    for i in entry_idx:
        target = min(i + hold_bars, n - 1)
        exit_pos = target
        for j in range(i + 1, target + 1):
            if stop_arr[j]:
                exit_pos = j
                break
        exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits