import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (30, 120, "int"),
    "ret_n": (3, 15, "int"),
    "atr_n": (7, 30, "int"),
    "ret_max": (0.3, 2.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_largo, ret_n, atr_n, ret_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_largo, min_periods=ma_largo).mean()

    close_ret_n_ago = close.shift(ret_n)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rolling_max = high.rolling(ma_largo, min_periods=ma_largo).max()
    pullback = rolling_max - close

    rolling_max_ret_n = high.rolling(ret_n, min_periods=ret_n).max()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_ret_n_ago"] = close_ret_n_ago
    out["atr"] = atr
    out["rolling_max"] = rolling_max
    out["pullback"] = pullback
    out["pullback_threshold"] = ret_max * atr
    out["rolling_max_ret_n"] = rolling_max_ret_n

    return out


def generate_signals(df, ma_largo, ret_n, atr_n, ret_max, hold_max):
    close = df["close"]
    ind = indicators(df, ma_largo, ret_n, atr_n, ret_max, hold_max)

    cond_estructura = close > ind["ma"]
    cond_retroceso_curso = close < ind["close_ret_n_ago"]
    cond_retroceso_contenido = ind["pullback"] < ind["pullback_threshold"]

    entries = cond_estructura & cond_retroceso_curso & cond_retroceso_contenido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    rolling_max_ret_n = ind["rolling_max_ret_n"]

    close_vals = close.values
    entries_vals = entries.values
    rmax_vals = rolling_max_ret_n.values

    exit_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            resolved = (not np.isnan(rmax_vals[i])) and (close_vals[i] > rmax_vals[i])
            timed_out = bars_since_entry >= hold_max
            if resolved or timed_out:
                exit_vals[i] = True
                in_position = False
                bars_since_entry = 0
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exit_vals, index=df.index)

    return entries, exits