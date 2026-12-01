import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_norm": (5, 30, "int"),
    "mult_act": (1.2, 4.0, "float"),
    "d_max_ratio": (0.2, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_norm, mult_act, d_max_ratio, hold_bars):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    act = volume

    # Normas calculadas sobre barras PASADAS (excluyendo la actual) para
    # evitar cualquier referencia circular con la barra de señal.
    act_med = volume.shift(1).rolling(window=n_norm, min_periods=n_norm).mean()

    denom = volume.where(volume != 0, np.nan)
    disp = (close - open_).abs() / denom
    disp_avg = disp.shift(1).rolling(window=n_norm, min_periods=n_norm).mean()

    out = pd.DataFrame(
        {
            "act": act,
            "act_med": act_med,
            "disp": disp,
            "disp_avg": disp_avg,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_norm, mult_act, d_max_ratio, hold_bars):
    ind = indicators(df, n_norm, mult_act, d_max_ratio, hold_bars)

    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    cond_act = ind["act"] > (mult_act * ind["act_med"])
    cond_disp = ind["disp"] < (d_max_ratio * ind["disp_avg"])
    cond_buy = close > open_
    valid = ind["act_med"].notna() & ind["disp_avg"].notna()

    entries_bool = (cond_act & cond_disp & cond_buy & valid).fillna(False)

    # Copias explícitas y arrays nuevos (writable) para evitar operar sobre
    # buffers de solo lectura provenientes de los bloques internos de pandas.
    entries_arr = entries_bool.to_numpy(dtype=bool, copy=True)
    close_arr = close.to_numpy(dtype=float, copy=True)
    low_arr = low.to_numpy(dtype=float, copy=True)

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    signal_low = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                signal_low = low_arr[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            invalidated = close_arr[i] < signal_low
            time_exit = bars_since_entry >= hold_bars
            if invalidated or time_exit:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits