import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (20, 150, "int"),
    "exit_n": (5, 40, "int"),
    "atr_trail": (1.0, 5.0, "float"),
}


def _broker_hour(df):
    idx = df.index
    if hasattr(idx, "hour"):
        return pd.Series(idx.hour, index=df.index)
    return pd.Series(pd.to_datetime(idx).hour, index=df.index)


def indicators(df, n_trend, exit_n, atr_trail):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()
    sma_trend_slope = sma_trend - sma_trend.shift(12)
    close_vs_lag = close - close.shift(n_trend)

    sma_exit = close.rolling(window=exit_n, min_periods=exit_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    hour = _broker_hour(df)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_slope"] = sma_trend_slope
    out["close_vs_lag"] = close_vs_lag
    out["sma_exit"] = sma_exit
    out["atr20"] = atr20
    out["broker_hour"] = hour
    out["atr_trail_band"] = atr_trail * atr20
    return out


def generate_signals(df, n_trend, exit_n, atr_trail):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, n_trend, exit_n, atr_trail)
    sma_trend = ind["sma_trend"]
    sma_trend_slope = ind["sma_trend_slope"]
    close_vs_lag = ind["close_vs_lag"]
    sma_exit = ind["sma_exit"]
    atr20 = ind["atr20"]
    hour = ind["broker_hour"]

    entry_hours = {10, 12, 14, 16}
    exit_hours = {10, 12, 14, 16, 18}

    is_entry_hour = hour.isin(entry_hours)
    is_exit_hour = hour.isin(exit_hours)

    cond_a = close > sma_trend
    cond_b = close_vs_lag > 0
    cond_c = sma_trend_slope > 0

    raw_entry_ok = cond_a & cond_b & cond_c & is_entry_hour
    raw_entry_ok = raw_entry_ok.fillna(False)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_exit_vals = sma_exit.values
    atr_vals = atr20.values
    entry_ok_vals = raw_entry_ok.values
    exit_hour_vals = is_exit_hour.values

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf
    max_hold = 2 * n_trend

    for i in range(n):
        if not in_position:
            if entry_ok_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                running_max_close = close_vals[i]
        else:
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            if exit_hour_vals[i]:
                sma_e = sma_exit_vals[i]
                atr_v = atr_vals[i]

                cond_exit_a = (not np.isnan(sma_e)) and (close_vals[i] < sma_e)
                cond_exit_b = (not np.isnan(atr_v)) and (
                    close_vals[i] < (running_max_close - atr_trail * atr_v)
                )
                bars_held = i - entry_idx
                cond_exit_c = bars_held >= max_hold

                if cond_exit_a or cond_exit_b or cond_exit_c:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    running_max_close = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits