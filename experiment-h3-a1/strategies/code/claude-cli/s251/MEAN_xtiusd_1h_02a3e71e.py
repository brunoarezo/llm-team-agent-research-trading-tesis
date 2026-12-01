import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.5, 3.0, "float"),
    "vol_window": (10, 60, "int"),
    "median_window": (100, 900, "int"),
    "hold_max": (3, 30, "int"),
    "open_window": (0, 2, "int"),
}


def _window_hours(open_window):
    if open_window == 0:
        return {6, 7, 8}
    elif open_window == 1:
        return {13, 14}
    else:
        return {6, 7, 8, 13, 14}


def indicators(df, k_sigma, vol_window, median_window, hold_max, open_window):
    close = df["close"]

    r = close / close.shift(1) - 1.0
    sigma = r.rolling(window=vol_window, min_periods=vol_window).std()
    sigma_shifted = sigma.shift(1)

    sigma_median = sigma_shifted.rolling(
        window=median_window, min_periods=median_window
    ).median()

    hour_utc = pd.Series(df.index.hour, index=df.index)
    hours = _window_hours(open_window)
    in_window = hour_utc.isin(hours)

    threshold = -k_sigma * sigma_shifted

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma_shifted
    out["sigma_median"] = sigma_median
    out["hour_utc"] = hour_utc
    out["in_open_window"] = in_window
    out["drop_threshold"] = threshold
    out["regime_active"] = sigma_shifted > sigma_median

    return out


def generate_signals(df, k_sigma, vol_window, median_window, hold_max, open_window):
    close = df["close"]
    ind = indicators(df, k_sigma, vol_window, median_window, hold_max, open_window)

    r = ind["r"]
    sigma = ind["sigma"]
    sigma_median = ind["sigma_median"]
    in_window = ind["in_open_window"]

    valid = sigma.notna() & sigma_median.notna() & r.notna()

    drop_condition = r <= (-k_sigma * sigma)
    regime_condition = sigma > sigma_median

    entries = valid & drop_condition & in_window & regime_condition
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()

    in_position = False
    position_entry_idx = -1
    target_close = np.nan

    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                position_entry_idx = i
                target_close = close_vals[i - 1] if i - 1 >= 0 else np.nan
        else:
            bars_held = i - position_entry_idx
            recovered = (not np.isnan(target_close)) and (close_vals[i] > target_close)
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                position_entry_idx = -1
                target_close = np.nan

    return entries, exits