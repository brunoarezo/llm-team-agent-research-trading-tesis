import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (15, 45, "int"),
    "k_ent": (1.0, 3.0, "float"),
    "k_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_ma, k_ent, k_stop, hold_max):
    close = df["close"]
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    sd = close.rolling(window=n_ma, min_periods=n_ma).std()

    lower_entry = ma - k_ent * sd
    lower_stop = ma - k_stop * sd

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_entry"] = lower_entry
    out["lower_stop"] = lower_stop
    out["close"] = close
    return out


def generate_signals(df, n_ma, k_ent, k_stop, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_ma, k_ent, k_stop, hold_max)
    ma = ind["ma"]
    lower_entry = ind["lower_entry"]
    lower_stop = ind["lower_stop"]

    close_prev = close.shift(1)

    raw_entry = (close < lower_entry) & (close > close_prev)
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    ma_vals = ma.to_numpy()
    lower_stop_vals = lower_stop.to_numpy()
    close_vals = close.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    valid_vals = (~ma.isna() & ~lower_stop.isna()).to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if valid_vals[i] and raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = False
            if valid_vals[i]:
                if close_vals[i] >= ma_vals[i]:
                    do_exit = True
                elif close_vals[i] < lower_stop_vals[i]:
                    do_exit = True
            if bars_in_pos >= hold_max:
                do_exit = True

            if do_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits