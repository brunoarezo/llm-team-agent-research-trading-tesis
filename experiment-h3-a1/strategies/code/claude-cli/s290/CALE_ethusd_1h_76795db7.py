import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (0, 20, "int"),
    "k": (2, 24, "int"),
    "h_salida": (0, 20, "int"),
    "hold_max": (24, 96, "int"),
}


def indicators(df, h_ini, k, h_salida, hold_max):
    hour = df.index.hour
    dow = df.index.dayofweek  # 5 = sábado, 0 = lunes

    ret_k = df["close"].pct_change(k)

    vol_median_100 = df["volume"].rolling(100, min_periods=20).median()
    vol_ratio = df["volume"] / vol_median_100

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["dow"] = dow
    out["ret_k"] = ret_k
    out["vol_median_100"] = vol_median_100
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, h_ini, k, h_salida, hold_max):
    ind = indicators(df, h_ini, k, h_salida, hold_max)

    hour = ind["hour"]
    dow = ind["dow"]

    h_fin = (h_ini + 3) % 24
    if h_ini <= h_fin:
        in_window = (hour >= h_ini) & (hour <= h_fin)
    else:
        in_window = (hour >= h_ini) | (hour <= h_fin)

    is_saturday = dow == 5
    is_monday = dow == 0

    weekend_giveback = ind["ret_k"] < 0
    thin_book = ind["vol_ratio"] < 1.0

    entries = is_saturday & in_window & weekend_giveback & thin_book
    entries = entries.fillna(False)

    exit_time_signal = is_monday & (hour == h_salida)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_time_arr = exit_time_signal.to_numpy()

    last_exit_pos = -1
    for pos in entry_idx:
        if pos <= last_exit_pos:
            continue
        max_pos = min(pos + hold_max, n - 1)
        exit_pos = None
        for j in range(pos + 1, max_pos + 1):
            if exit_time_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_pos
        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits