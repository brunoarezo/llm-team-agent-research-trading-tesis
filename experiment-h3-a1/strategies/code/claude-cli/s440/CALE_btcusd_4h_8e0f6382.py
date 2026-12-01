import pandas as pd
import numpy as np

PARAM_SPACE = {
    "prev_bars": (3, 12, "int"),
    "prev_ret_max": (0.0, 0.03, "float"),
    "hold_bars": (3, 6, "int"),
    "tp_atr": (1.0, 2.0, "float"),
    "atr_n": (30, 60, "int"),
}


def indicators(df, prev_bars, prev_ret_max, hold_bars, tp_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    is_monday = df.index.dayofweek == 0

    # trailing return over prev_bars bars, using only past data (no lookahead)
    prev_return = close.pct_change(prev_bars)

    # ATR(atr_n) using only past data
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["is_monday"] = is_monday
    out["prev_return"] = prev_return
    out["atr"] = atr
    out["tp_level"] = close + tp_atr * atr
    return out


def generate_signals(df, prev_bars, prev_ret_max, hold_bars, tp_atr, atr_n):
    close = df["close"]
    ind = indicators(df, prev_bars, prev_ret_max, hold_bars, tp_atr, atr_n)

    is_monday = ind["is_monday"]
    prev_return = ind["prev_return"]
    atr = ind["atr"]

    entries = is_monday & (prev_return < prev_ret_max) & prev_return.notna() & atr.notna()

    entries = entries.fillna(False)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    idx_positions = np.arange(n)
    entry_positions = idx_positions[entries.values]

    is_monday_arr = is_monday.values
    close_arr = close.values
    atr_arr = atr.values

    for pos in entry_positions:
        entry_close = close_arr[pos]
        entry_atr = atr_arr[pos]
        if np.isnan(entry_atr):
            continue
        tp_level = entry_close + tp_atr * entry_atr

        max_hold_pos = min(pos + hold_bars, n - 1)
        exit_pos = max_hold_pos  # default: time-based exit

        for j in range(pos + 1, max_hold_pos + 1):
            still_monday = is_monday_arr[j]
            if (not still_monday) and (close_arr[j] > tp_level):
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits