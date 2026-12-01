import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "retro_n": (5, 30, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_largo, retro_n, pullback_atr, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rolling_high_n = high.rolling(retro_n, min_periods=retro_n).max()
    rolling_low_n = low.rolling(retro_n, min_periods=retro_n).min()

    is_local_low = (low == rolling_low_n).astype(float)

    pullback_units = (rolling_high_n - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["atr"] = atr
    out["rolling_high_n"] = rolling_high_n
    out["rolling_low_n"] = rolling_low_n
    out["is_local_low"] = is_local_low
    out["pullback_units"] = pullback_units
    return out


def generate_signals(df, ma_largo, retro_n, pullback_atr, atr_n, hold_max):
    ind = indicators(df, ma_largo, retro_n, pullback_atr, atr_n, hold_max)

    close = df["close"].to_numpy()
    sma_largo = ind["sma_largo"].to_numpy()
    rolling_high_n = ind["rolling_high_n"].to_numpy()
    is_local_low = ind["is_local_low"].to_numpy()
    pullback_units = ind["pullback_units"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = (
        ~np.isnan(sma_largo)
        & ~np.isnan(rolling_high_n)
        & ~np.isnan(pullback_units)
    )

    in_position = False
    ref_high = np.nan
    bars_since_entry = 0

    for t in range(n):
        if not valid[t]:
            continue

        if not in_position:
            trend_ok = close[t] > sma_largo[t]
            pullback_trigger = (is_local_low[t] > 0.5) or (
                pullback_units[t] >= pullback_atr
            )
            if trend_ok and pullback_trigger:
                entries[t] = True
                in_position = True
                ref_high = rolling_high_n[t]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            broke_out = close[t] > ref_high
            time_stop = bars_since_entry >= hold_max
            regime_break = close[t] < sma_largo[t]
            if broke_out or time_stop or regime_break:
                exits[t] = True
                in_position = False
                ref_high = np.nan
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits