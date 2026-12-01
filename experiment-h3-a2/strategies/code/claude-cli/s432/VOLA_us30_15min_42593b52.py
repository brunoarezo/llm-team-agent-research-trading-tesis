import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (20, 900, "int"),
    "ref_window": (1000, 25000, "int"),
    "q_in": (0.15, 0.55, "float"),
    "q_out": (0.45, 0.85, "float"),
    "min_hold": (50, 900, "int"),
}


def indicators(df, vol_window, ref_window, q_in, q_out, min_hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    rv_q_in = rv.rolling(window=ref_window, min_periods=vol_window).quantile(q_in)
    rv_q_out = rv.rolling(window=ref_window, min_periods=vol_window).quantile(q_out)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_q_in"] = rv_q_in
    out["rv_q_out"] = rv_q_out
    out["low_vol_state"] = (rv < rv_q_in).astype(float)
    out["high_vol_state"] = (rv > rv_q_out).astype(float)
    return out


def generate_signals(df, vol_window, ref_window, q_in, q_out, min_hold):
    ind = indicators(df, vol_window, ref_window, q_in, q_out, min_hold)
    rv = ind["rv"]
    rv_q_in = ind["rv_q_in"]
    rv_q_out = ind["rv_q_out"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = rv.notna() & rv_q_in.notna() & rv_q_out.notna()

    low_state = valid & (rv < rv_q_in)
    high_state = valid & (rv > rv_q_out)

    in_position = False
    bars_in_pos = 0

    low_arr = low_state.to_numpy()
    high_arr = high_state.to_numpy()
    valid_arr = valid.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            # señal de entrada evaluada sobre la barra previa cerrada (low_arr ya
            # usa solo datos hasta i, decisión ejecutada en barra i -> siguiente barra)
            if i > 0 and valid_arr[i - 1] and low_arr[i - 1]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if i > 0 and valid_arr[i - 1] and high_arr[i - 1] and bars_in_pos >= min_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits