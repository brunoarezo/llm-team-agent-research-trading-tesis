import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ref": (10, 60, "int"),
    "n_vol": (10, 60, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "n_pend": (5, 40, "int"),
    "k_salida": (1.0, 6.0, "float"),
}


def indicators(df, n_ref, n_vol, k_entrada, n_pend, k_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    m = close.ewm(span=n_ref, adjust=False, min_periods=n_ref).mean()

    log_ret = np.log(close / close.shift(1))
    s = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    vol_price = (s * close).replace(0.0, np.nan)
    diff = (close - m) / vol_price

    m_slope = m - m.shift(n_pend)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_vol, min_periods=n_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["s"] = s
    out["diff"] = diff
    out["m_slope"] = m_slope
    out["atr"] = atr
    return out


def generate_signals(df, n_ref, n_vol, k_entrada, n_pend, k_salida):
    ind = indicators(df, n_ref, n_vol, k_entrada, n_pend, k_salida)
    close = df["close"]

    diff_prev = ind["diff"].shift(1)
    slope_prev = ind["m_slope"].shift(1)
    atr = ind["atr"]

    entry_cond = ((diff_prev > k_entrada) & (slope_prev > 0.0)).fillna(False)
    exit_diff_cond = (ind["diff"] < 0.0).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_cond.to_numpy()
    exit_diff_arr = exit_diff_cond.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    in_position = False
    running_max_close = -np.inf

    for i in range(n):
        if not in_position:
            if entry_arr[i] and not np.isnan(atr_arr[i]):
                in_position = True
                entries[i] = True
                running_max_close = close_arr[i]
        else:
            if close_arr[i] > running_max_close:
                running_max_close = close_arr[i]

            if not np.isnan(atr_arr[i]):
                trailing_stop = running_max_close - k_salida * atr_arr[i]
            else:
                trailing_stop = -np.inf

            trail_hit = close_arr[i] < trailing_stop
            lose_ref_hit = exit_diff_arr[i]

            if trail_hit or lose_ref_hit:
                exits[i] = True
                in_position = False
                running_max_close = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits