import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "ma_len": (10, 60, "int"),
    "ult_n": (2, 10, "int"),
    "hold_bars": (4, 24, "int"),
    "take_pct": (0.01, 0.08, "float"),
}


def indicators(df, dia_entrada, ma_len, ult_n, hold_bars, take_pct):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    ret_prev_n = close.pct_change(ult_n)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_dow = (dow == dia_entrada)
    prev_dow = dow.shift(1)
    is_first_bar_of_day = is_target_dow & (prev_dow != dia_entrada)

    below_ma = close < ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_prev_n"] = ret_prev_n
    out["dow"] = dow
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(int)
    out["below_ma"] = below_ma.astype(int)
    return out


def generate_signals(df, dia_entrada, ma_len, ult_n, hold_bars, take_pct):
    close = df["close"]
    n = len(df)

    ind = indicators(df, dia_entrada, ma_len, ult_n, hold_bars, take_pct)
    ma = ind["ma"]
    ret_prev_n = ind["ret_prev_n"]
    is_first_bar_of_day = ind["is_first_bar_of_day"].astype(bool)
    below_ma = ind["below_ma"].astype(bool)

    weakness_confirmed = ret_prev_n < 0

    raw_entry = is_first_bar_of_day & below_ma & weakness_confirmed
    raw_entry = raw_entry & ma.notna() & ret_prev_n.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close_vals = close.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            take_hit = close_vals[i] >= entry_price * (1.0 + take_pct)
            time_hit = bars_held >= hold_bars
            if take_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits