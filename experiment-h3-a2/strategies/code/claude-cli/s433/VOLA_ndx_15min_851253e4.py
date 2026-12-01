import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_window": (8, 60, "int"),
    "rv_q": (0.1, 0.45, "float"),
    "rv_hist": (200, 1200, "int"),
    "trend_window": (30, 220, "int"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, rv_window, rv_q, rv_hist, trend_window, max_hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = (log_ret ** 2).rolling(window=rv_window, min_periods=rv_window).sum()

    rv_quantile = rv.rolling(window=rv_hist, min_periods=rv_hist).quantile(rv_q)
    rv_median = rv.rolling(window=rv_hist, min_periods=rv_hist).median()

    trend_ma = close.rolling(window=trend_window, min_periods=trend_window).mean()

    calm_state = rv < rv_quantile
    above_trend = close > trend_ma

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_quantile"] = rv_quantile
    out["rv_median"] = rv_median
    out["trend_ma"] = trend_ma
    out["calm_state"] = calm_state.astype(float)
    out["above_trend"] = above_trend.astype(float)

    return out


def generate_signals(df, rv_window, rv_q, rv_hist, trend_window, max_hold):
    ind = indicators(df, rv_window, rv_q, rv_hist, trend_window, max_hold)

    calm_state = ind["calm_state"].fillna(0).astype(bool)
    above_trend = ind["above_trend"].fillna(0).astype(bool)
    rv = ind["rv"]
    rv_median = ind["rv_median"]

    calm_prev = calm_state.shift(1).fillna(False).astype(bool)
    cross_into_calm = calm_state & (~calm_prev)

    valid = ind["rv_quantile"].notna() & ind["rv_median"].notna() & ind["trend_ma"].notna()

    entries = cross_into_calm & above_trend & valid
    entries = entries.fillna(False)

    vol_exit_raw = rv > rv_median
    vol_exit = vol_exit_raw.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    vol_exit_arr = vol_exit.to_numpy()

    in_position = False
    bars_held = 0
    active_entry_idx = -1

    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if in_position:
            bars_held += 1
            if vol_exit_arr[i] or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

        if not in_position and i in entry_set:
            in_position = True
            bars_held = 0
            active_entry_idx = i

    return entries, exits