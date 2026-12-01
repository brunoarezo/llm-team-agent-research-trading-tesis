import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k": (1.0, 3.0, "float"),
    "m": (2, 15, "int"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n, k, m, hold_max):
    close = df["close"]

    sma = close.rolling(n).mean()
    std = close.rolling(n).std()
    lower_band = sma - k * std

    ret_m = close.pct_change(m)
    ret_m_min_n = ret_m.rolling(n).min()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["ret_m"] = ret_m
    out["ret_m_min_n"] = ret_m_min_n
    out["is_extreme"] = ret_m <= ret_m_min_n
    out["below_band"] = close < lower_band
    return out


def generate_signals(df, n, k, m, hold_max):
    close = df["close"]

    ind = indicators(df, n, k, m, hold_max)

    prev_close = close.shift(1)
    prev_below_band = ind["below_band"].shift(1)
    prev_is_extreme = ind["is_extreme"].shift(1)

    entries_raw = (prev_close < ind["lower_band"].shift(1)) & prev_below_band & prev_is_extreme
    entries_raw = entries_raw.fillna(False)

    n_rows = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = ind["sma"].to_numpy()

    entries_out = np.zeros(n_rows, dtype=bool)
    exits_out = np.zeros(n_rows, dtype=bool)

    for i in range(n_rows):
        if in_position:
            bars_in_pos += 1
            sma_now = sma_arr[i]
            cross_up = (not np.isnan(sma_now)) and (close_arr[i] > sma_now)
            timed_out = bars_in_pos >= hold_max
            if cross_up or timed_out:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits