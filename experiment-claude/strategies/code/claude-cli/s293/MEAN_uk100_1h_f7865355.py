import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (0.3, 2.5, "float"),
    "hold_max": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, k_atr, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    close_lag1 = close.shift(1)
    close_lag2 = close.shift(2)
    close_lag3 = close.shift(3)

    three_down = (close < close_lag1) & (close_lag1 < close_lag2) & (close_lag2 < close_lag3)

    cum_drop = close_lag3 - close
    atr_prev = atr.shift(1)
    drop_ratio = cum_drop / atr_prev

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_drop"] = cum_drop
    out["drop_ratio"] = drop_ratio
    out["close_pos"] = close_pos
    out["three_down"] = three_down.astype(float)
    return out


def generate_signals(df, atr_n, k_atr, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    close_lag1 = close.shift(1)
    close_lag2 = close.shift(2)
    close_lag3 = close.shift(3)

    three_down = (close < close_lag1) & (close_lag1 < close_lag2) & (close_lag2 < close_lag3)

    cum_drop = close_lag3 - close
    atr_prev = atr.shift(1)
    drop_condition = cum_drop > (k_atr * atr_prev)

    bar_range = (high - low)
    safe_range = bar_range.replace(0, np.nan)
    close_pos = (close - low) / safe_range
    pos_condition = close_pos < 0.35

    entry_signal = (three_down & drop_condition & pos_condition).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy(dtype=float)
    atr_vals = atr.to_numpy(dtype=float)
    entry_signal_vals = entry_signal.to_numpy(dtype=bool)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    entry_ref_close = np.nan  # close[t-1] of the entry signal bar

    i = 0
    while i < n:
        if not in_position:
            # signal generated at bar i-1 (already closed) triggers entry at open of bar i
            if i >= 1 and entry_signal_vals[i - 1]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i - 1]
                entry_ref_close = close_vals[i - 1]
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * entry_atr if not np.isnan(entry_atr) else np.nan

            cond_profit_exit = close_vals[i] > entry_ref_close
            cond_time_exit = bars_held >= hold_max
            cond_stop_exit = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)

            if cond_profit_exit or cond_time_exit or cond_stop_exit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                entry_ref_close = np.nan
        i += 1

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits