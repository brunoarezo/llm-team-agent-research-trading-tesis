import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (200, 600, "int"),
    "pull_n": (10, 45, "int"),
    "struct_frac": (2.0, 6.0, "float"),
    "hold_max": (24, 96, "int"),
}


def indicators(df, trend_n, pull_n, struct_frac, hold_max):
    close = df["close"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    ema_pull = close.ewm(span=pull_n, adjust=False, min_periods=pull_n).mean()

    struct_window = max(int(trend_n / struct_frac), 2)
    rolling_low = low.rolling(struct_window, min_periods=struct_window).min()

    trend_ok = close > sma_trend
    pullback = close < ema_pull
    no_breakdown = low > rolling_low

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["ema_pull"] = ema_pull
    out["rolling_low"] = rolling_low
    out["trend_ok"] = trend_ok.astype(float)
    out["pullback"] = pullback.astype(float)
    out["no_breakdown"] = no_breakdown.astype(float)
    return out


def generate_signals(df, trend_n, pull_n, struct_frac, hold_max):
    close = df["close"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    ema_pull = close.ewm(span=pull_n, adjust=False, min_periods=pull_n).mean()

    struct_window = max(int(trend_n / struct_frac), 2)
    rolling_low = low.rolling(struct_window, min_periods=struct_window).min()

    trend_ok = close > sma_trend
    pullback = close < ema_pull
    no_breakdown = low > rolling_low

    raw_entry = trend_ok & pullback & no_breakdown
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    bars_held = 0

    close_vals = close.values
    ema_vals = ema_pull.values
    sma_vals = sma_trend.values
    entry_signal = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = (not np.isnan(ema_vals[i])) and (close_vals[i] > ema_vals[i])
            regime_broken = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            timed_out = bars_held >= hold_max

            if recovered or regime_broken or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
            continue

        if entry_signal[i]:
            if i + 1 < n:
                entries.iloc[i + 1] = True
                in_position = True
                bars_held = 0

    return entries, exits