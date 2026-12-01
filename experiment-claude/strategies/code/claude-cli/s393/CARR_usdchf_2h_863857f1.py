import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (30, 220, "int"),
    "pull_len": (6, 25, "int"),
    "pull_atr": (0.3, 2.5, "float"),
    "hold_max": (8, 45, "int"),
}


def indicators(df, trend_len, pull_len, pull_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()

    prev_high = high.shift(1)
    rolling_max_high = prev_high.rolling(pull_len).max()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    pullback_depth = rolling_max_high - close
    pullback_threshold = pull_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["rolling_max_high"] = rolling_max_high
    out["atr14"] = atr14
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pullback_threshold
    out["uptrend"] = close > sma_trend
    out["low_holds_sma"] = low >= sma_trend
    return out


def generate_signals(df, trend_len, pull_len, pull_atr, hold_max):
    ind = indicators(df, trend_len, pull_len, pull_atr, hold_max)

    close = df["close"]
    sma_trend = ind["sma_trend"]
    rolling_max_high = ind["rolling_max_high"]
    pullback_depth = ind["pullback_depth"]
    pullback_threshold = ind["pullback_threshold"]

    uptrend = close > sma_trend
    pullback_deep_enough = pullback_depth > pullback_threshold
    pullback_not_break = df["low"] >= sma_trend

    entry_cond = uptrend & pullback_deep_enough & pullback_not_break
    entry_cond = entry_cond.fillna(False)

    valid = sma_trend.notna() & rolling_max_high.notna() & pullback_threshold.notna()
    entry_cond = entry_cond & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    close_vals = close.values
    sma_vals = sma_trend.values
    rolling_max_vals = rolling_max_high.values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                entry_idx = i
        else:
            bars_held += 1
            c = close_vals[i]
            s = sma_vals[i]
            rm = rolling_max_vals[i]

            exit_now = False
            if not np.isnan(rm) and c > rm:
                exit_now = True
            elif not np.isnan(s) and c < s:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_idx = -1

    return entries, exits