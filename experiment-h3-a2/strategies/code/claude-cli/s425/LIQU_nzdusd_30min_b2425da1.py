import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_n": (12, 60, "int"),
    "pierce_atr": (0.5, 2.5, "float"),
    "close_in_range_frac": (0.3, 0.8, "float"),
    "hold_max": (3, 20, "int"),
    "atr_period": (10, 30, "int"),
}


def indicators(df, lookback_n, pierce_atr, close_in_range_frac, hold_max, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_period, adjust=False, min_periods=atr_period).mean()

    # mínimo del rango anterior a la barra actual (no incluye la barra actual)
    range_min = low.shift(1).rolling(window=lookback_n, min_periods=lookback_n).min()

    pierce_threshold = range_min - pierce_atr * atr
    pierce_amount = range_min - low  # positivo si perfora el mínimo

    bar_range = (high - low).replace(0, np.nan)
    close_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_min"] = range_min
    out["pierce_threshold"] = pierce_threshold
    out["pierce_amount"] = pierce_amount
    out["close_in_range"] = close_in_range
    return out


def generate_signals(df, lookback_n, pierce_atr, close_in_range_frac, hold_max, atr_period):
    ind = indicators(df, lookback_n, pierce_atr, close_in_range_frac, hold_max, atr_period)

    low = df["low"]
    close = df["close"]

    range_min = ind["range_min"]
    pierce_threshold = ind["pierce_threshold"]
    close_in_range = ind["close_in_range"]

    valid = range_min.notna() & pierce_threshold.notna() & close_in_range.notna()

    entry_cond = valid & (low < pierce_threshold) & (close_in_range > close_in_range_frac)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    entry_range_min = np.nan

    entry_arr = entry_cond.values
    close_arr = close.values
    range_min_arr = range_min.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            exit_cond = False
            if not np.isnan(entry_range_min) and close_arr[t] > entry_range_min:
                exit_cond = True
            elif bars_held >= hold_max:
                exit_cond = True

            if exit_cond:
                exits_arr[t] = True
                in_position = False
                entry_idx = -1
                entry_range_min = np.nan
        else:
            if entry_arr[t]:
                entries_arr[t] = True
                in_position = True
                entry_idx = t
                entry_range_min = range_min_arr[t]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits