import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (64, 128, "int"),
    "n_hi": (72, 120, "int"),
    "pb_atr": (1.5, 3.0, "float"),
    "hold": (2, 5, "int"),
}


def indicators(df, n_trend, n_hi, pb_atr, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    tr = (high - low)
    atr24 = tr.rolling(24, min_periods=24).mean().shift(1)

    hi_prev = high.rolling(n_hi, min_periods=n_hi).max().shift(1)

    pullback_level = hi_prev - pb_atr * atr24

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr24"] = atr24
    out["hi_prev"] = hi_prev
    out["pullback_level"] = pullback_level
    out["close"] = close
    return out


def generate_signals(df, n_trend, n_hi, pb_atr, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    index = df.index

    ind = indicators(df, n_trend, n_hi, pb_atr, hold)
    sma_trend = ind["sma_trend"]
    hi_prev = ind["hi_prev"]
    pullback_level = ind["pullback_level"]

    hours = pd.Series(index.hour, index=index)
    tradable_hour = (hours >= 16) & (hours <= 22)

    cond_trend = close > sma_trend
    cond_pullback = close <= pullback_level
    valid = sma_trend.notna() & hi_prev.notna() & pullback_level.notna()

    raw_entry_signal = tradable_hour & cond_trend & cond_pullback & valid

    n = len(df)
    entries = pd.Series(False, index=index)
    exits = pd.Series(False, index=index)

    in_position = False
    entry_idx = -1
    entry_hi_prev = np.nan

    tradable_arr = tradable_hour.to_numpy()
    raw_entry_arr = raw_entry_signal.to_numpy()
    close_arr = close.to_numpy()
    hi_prev_arr = hi_prev.to_numpy()
    hours_arr = hours.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    pending_exit = False

    for t in range(n):
        if in_position:
            is_exit_bar = tradable_arr[t] and hours_arr[t] != 0

            if is_exit_bar:
                recovered = close_arr[t] >= entry_hi_prev
                hold_reached = (t - entry_idx) >= hold
                should_exit = recovered or hold_reached or pending_exit

                if should_exit:
                    exits_arr[t] = True
                    in_position = False
                    entry_idx = -1
                    entry_hi_prev = np.nan
                    pending_exit = False
                else:
                    pass
            else:
                pass
        else:
            if raw_entry_arr[t] and hours_arr[t] != 0:
                entries_arr[t] = True
                in_position = True
                entry_idx = t
                entry_hi_prev = hi_prev_arr[t]
                pending_exit = False

        if in_position and entry_idx >= 0:
            bars_held = t - entry_idx
            if bars_held >= hold:
                pending_exit = True

    entries = pd.Series(entries_arr, index=index)
    exits = pd.Series(exits_arr, index=index)

    return entries, exits