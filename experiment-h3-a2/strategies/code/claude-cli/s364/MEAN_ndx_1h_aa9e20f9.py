import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (60, 400, "int"),
    "pull_n": (4, 16, "int"),
    "k": (0.5, 3.0, "float"),
    "vol_ref": (30, 150, "int"),
    "hold_max": (8, 48, "int"),
}


def indicators(df, trend_n, pull_n, k, vol_ref, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma_trend = close.rolling(trend_n).mean()
    half = max(int(trend_n // 2), 1)
    sma_trend_half_ago = sma_trend.shift(half)

    ret_pull = close.pct_change(pull_n)
    ret_1 = close.pct_change(1)
    vol_pull = ret_1.rolling(vol_ref).std() * np.sqrt(pull_n)

    rolling_max_close = close.rolling(pull_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_half_ago"] = sma_trend_half_ago
    out["ret_pull"] = ret_pull
    out["vol_pull"] = vol_pull
    out["rolling_max_close"] = rolling_max_close
    out["close_minus_open"] = close - open_
    return out


def generate_signals(df, trend_n, pull_n, k, vol_ref, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_n, pull_n, k, vol_ref, hold_max)

    sma_trend = ind["sma_trend"]
    sma_trend_half_ago = ind["sma_trend_half_ago"]
    ret_pull = ind["ret_pull"]
    vol_pull = ind["vol_pull"]
    rolling_max_close = ind["rolling_max_close"]

    bull_regime = (close > sma_trend) & (sma_trend > sma_trend_half_ago)
    anomalous_drop = (ret_pull < 0) & (ret_pull < -k * vol_pull)
    absorption = close > open_

    valid = sma_trend.notna() & sma_trend_half_ago.notna() & ret_pull.notna() & vol_pull.notna()

    entries = bull_regime & anomalous_drop & absorption & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_close = np.nan
    sma_vals = sma_trend.values
    close_vals = close.values
    rmc_vals = rolling_max_close.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_target = (not np.isnan(target_close)) and (close_vals[i] > target_close)
            cond_regime = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            cond_time = bars_held >= hold_max
            if cond_target or cond_regime or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_close = np.nan
            continue

        if entries_vals[i]:
            in_position = True
            entry_idx = i
            target_close = rmc_vals[i]

    return entries, exits