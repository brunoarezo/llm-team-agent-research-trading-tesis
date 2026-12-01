import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (60, 320, "int"),
    "pull_window": (8, 45, "int"),
    "pull_pct": (0.08, 0.45, "float"),
    "atr_stop": (1.2, 4.0, "float"),
    "max_hold": (6, 45, "int"),
}


def indicators(df, trend_len, pull_window, pull_pct, atr_stop, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    roll_low = low.rolling(pull_window, min_periods=pull_window).min()
    roll_high = high.rolling(pull_window, min_periods=pull_window).max()

    denom = (roll_high - roll_low).replace(0, np.nan)
    pct_in_range = (close - roll_low) / denom

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["roll_low"] = roll_low
    out["roll_high"] = roll_high
    out["pct_in_range"] = pct_in_range
    out["atr"] = atr
    out["uptrend"] = (close > sma_trend).astype(float)
    out["pullback_zone"] = (pct_in_range <= pull_pct).astype(float)
    return out


def generate_signals(df, trend_len, pull_window, pull_pct, atr_stop, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, trend_len, pull_window, pull_pct, atr_stop, max_hold)
    sma_trend = ind["sma_trend"]
    roll_high = ind["roll_high"]
    atr = ind["atr"]
    pct_in_range = ind["pct_in_range"]

    uptrend = close > sma_trend
    pullback = pct_in_range <= pull_pct

    valid = sma_trend.notna() & roll_high.notna() & atr.notna() & pct_in_range.notna()

    raw_entry_signal = uptrend & pullback & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_target_high = np.nan
    entry_price = np.nan

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    sma_vals = sma_trend.values
    atr_vals = atr.values
    roll_high_vals = roll_high.values
    signal_vals = raw_entry_signal.values

    for t in range(n):
        if not in_position:
            # check signal from bar t (decided at close of t), entry at open of t+1 happens
            # by marking entries at t+1 when signal at t is True.
            if t > 0 and signal_vals[t - 1]:
                entries.iat[t] = True
                in_position = True
                entry_idx = t
                entry_target_high = roll_high_vals[t - 1]
                entry_price = df["open"].iat[t] if "open" in df.columns else close_vals[t]
        else:
            bars_held = t - entry_idx
            cond_absorbed = close_vals[t] >= entry_target_high if not np.isnan(entry_target_high) else False
            cond_regime_break = (not np.isnan(sma_vals[t])) and (close_vals[t] < sma_vals[t])
            cond_stop = False
            if not np.isnan(atr_vals[entry_idx]) and not np.isnan(entry_price):
                stop_level = entry_price - atr_stop * atr_vals[entry_idx]
                cond_stop = close_vals[t] <= stop_level
            cond_max_hold = bars_held >= max_hold

            if cond_absorbed or cond_regime_break or cond_stop or cond_max_hold:
                exits.iat[t] = True
                in_position = False
                entry_idx = -1
                entry_target_high = np.nan
                entry_price = np.nan

    return entries, exits