import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "n_largo": (60, 250, "int"),
    "p_alto": (80.0, 97.0, "float"),
    "hold_max": (5, 40, "int"),
    "n_low": (5, 30, "int"),
}


def indicators(df, n_vol, n_largo, p_alto, hold_max, n_low):
    n_vol = int(n_vol)
    n_largo = int(n_largo)
    hold_max = int(hold_max)
    n_low = int(n_low)

    log_ret = np.log(df["close"] / df["close"].shift(1))
    vol_r = log_ret.rolling(n_vol).std()

    # percentil rolling causal: usa solo datos hasta la barra actual (inclusive)
    def rolling_pct_rank(s, window, q):
        def _pct(x):
            if np.isnan(x[-1]):
                return np.nan
            return np.nanpercentile(x, q)
        return s.rolling(window, min_periods=window).apply(
            lambda x: np.nanpercentile(x, q), raw=True
        )

    vol_threshold = vol_r.rolling(n_largo, min_periods=n_largo).apply(
        lambda x: np.nanpercentile(x, p_alto), raw=True
    )

    vol_median = vol_r.rolling(n_largo, min_periods=n_largo).median()

    low_min_prev = df["low"].shift(1).rolling(n_low, min_periods=n_low).min()

    out = pd.DataFrame(index=df.index)
    out["vol_r"] = vol_r
    out["vol_threshold"] = vol_threshold
    out["vol_median"] = vol_median
    out["low_min_prev"] = low_min_prev
    return out


def generate_signals(df, n_vol, n_largo, p_alto, hold_max, n_low):
    ind = indicators(df, n_vol, n_largo, p_alto, hold_max, n_low)

    vol_r = ind["vol_r"]
    vol_threshold = ind["vol_threshold"]
    vol_median = ind["vol_median"]
    low_min_prev = ind["low_min_prev"]

    vol_r_prev = vol_r.shift(1)
    vol_threshold_prev = vol_threshold.shift(1)

    peak_was_extreme = vol_r_prev > vol_threshold_prev
    contracting_now = vol_r < vol_r_prev
    not_free_fall = df["close"] > low_min_prev

    entries = (peak_was_extreme & contracting_now & not_free_fall).fillna(False)

    vol_prima_cobrada = vol_r < vol_median

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_signal_arr = vol_prima_cobrada.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    hold_max_i = int(hold_max)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_signal_arr[i] or bars_held >= hold_max_i:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits