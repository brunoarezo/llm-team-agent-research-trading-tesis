import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cierre_frac": (0.15, 0.45, "float"),
    "ret_mult": (0.5, 3.0, "float"),
    "vol_pctl": (1.0, 2.5, "float"),
    "ma_n": (5, 20, "int"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, cierre_frac, ret_mult, vol_pctl, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    ret = close.pct_change()
    vol_n = ma_n
    ret_std = ret.rolling(vol_n, min_periods=vol_n).std()

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    vol_ratio = volume / vol_median

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_ratio"] = vol_ratio
    out["ma"] = ma
    out["ret_threshold"] = ret_mult * ret_std
    return out


def generate_signals(df, cierre_frac, ret_mult, vol_pctl, ma_n, hold_max):
    ind = indicators(df, cierre_frac, ret_mult, vol_pctl, ma_n, hold_max)
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_pos = ind["close_pos"]
    ret = ind["ret"]
    ret_threshold = ind["ret_threshold"]
    vol_ratio = ind["vol_ratio"]
    ma = ind["ma"]

    cond_close = close_pos < cierre_frac
    cond_ret = (ret < 0) & (ret.abs() > ret_threshold)
    cond_vol = vol_ratio > vol_pctl

    is_entry_bar = cond_close & cond_ret & cond_vol
    is_entry_bar.iloc[0] = False  # nunca en la primera barra de la serie

    # Evitar entrar en la primera barra de cada sesion (hueco overnight)
    session_date = pd.Series(df.index.date, index=df.index)
    is_first_of_session = session_date != session_date.shift(1)
    is_entry_bar = is_entry_bar & (~is_first_of_session)

    in_position = False
    bars_held = 0
    entry_idx = -1

    close_vals = close.values
    ma_vals = ma.values
    entry_signal_vals = is_entry_bar.values
    session_vals = session_date.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                entry_idx = i
        else:
            bars_held += 1
            exit_now = False

            if not np.isnan(ma_vals[i]) and close_vals[i] > ma_vals[i]:
                exit_now = True

            if bars_held >= hold_max:
                exit_now = True

            if i == n - 1:
                exit_now = True
            elif session_vals[i] != session_vals[i + 1]:
                # fin de sesion antes de cerrar la barra actual
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits