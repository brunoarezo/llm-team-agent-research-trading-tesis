import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (80, 260, "int"),
    "fast_ma": (10, 40, "int"),
    "slope_lookback": (10, 60, "int"),
    "k_pullback": (0.5, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, slow_ma, fast_ma, slope_lookback, k_pullback, hold_max):
    close = df["close"]

    slow_mean = close.rolling(slow_ma, min_periods=slow_ma).mean()
    fast_mean = close.rolling(fast_ma, min_periods=fast_ma).mean()

    slow_mean_past = slow_mean.shift(slope_lookback)
    slow_slope_up = slow_mean > slow_mean_past

    tr = _true_range(df)
    atr_fast = tr.rolling(fast_ma, min_periods=fast_ma).mean()

    displacement = (close - fast_mean) / atr_fast.replace(0.0, np.nan)

    uptrend = close > slow_mean

    out = pd.DataFrame(index=df.index)
    out["slow_mean"] = slow_mean
    out["fast_mean"] = fast_mean
    out["slow_mean_past"] = slow_mean_past
    out["slow_slope_up"] = slow_slope_up.astype(float)
    out["atr_fast"] = atr_fast
    out["displacement"] = displacement
    out["uptrend"] = uptrend.astype(float)
    out["k_pullback_threshold"] = -float(k_pullback)
    return out


def generate_signals(df, slow_ma, fast_ma, slope_lookback, k_pullback, hold_max):
    ind = indicators(df, slow_ma, fast_ma, slope_lookback, k_pullback, hold_max)

    close = df["close"]

    valid = (
        ind["slow_mean"].notna()
        & ind["fast_mean"].notna()
        & ind["slow_mean_past"].notna()
        & ind["displacement"].notna()
    )

    long_condition = (
        (close > ind["slow_mean"])
        & (ind["slow_slope_up"] > 0.5)
        & (ind["displacement"] < -float(k_pullback))
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = long_condition.to_numpy()
    close_arr = close.to_numpy()
    fast_mean_arr = ind["fast_mean"].to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            resolved = (not np.isnan(fast_mean_arr[i])) and (close_arr[i] > fast_mean_arr[i])
            timed_out = bars_in_position >= hold_max
            if resolved or timed_out:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits