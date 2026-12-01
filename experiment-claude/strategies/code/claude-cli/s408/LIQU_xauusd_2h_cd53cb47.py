import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (8, 40, "int"),
    "k_ext": (0.6, 2.0, "float"),
    "n_tend": (120, 500, "int"),
    "hold_bars": (6, 30, "int"),
    "stop_sigma": (1.5, 4.0, "float"),
}


def indicators(df, n_lookback, k_ext, n_tend, hold_bars, stop_sigma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    sigma = ret.rolling(200).std().shift(1)

    roll_max = close.shift(1).rolling(n_lookback).max()
    dd = close / roll_max - 1.0

    thresh = -k_ext * sigma * np.sqrt(n_lookback)

    sma_tend = close.rolling(n_tend).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    exhaustion = (close > close.shift(1)) | (close_pos >= 0.4)

    target_level = close.shift(1).rolling(n_lookback).max() - 0.5 * np.abs(
        dd * close
    )

    out = pd.DataFrame(index=df.index)
    out["sigma"] = sigma
    out["dd"] = dd
    out["thresh"] = thresh
    out["sma_tend"] = sma_tend
    out["close_pos"] = close_pos
    out["exhaustion"] = exhaustion.astype(float)
    out["target_level"] = target_level
    return out


def generate_signals(df, n_lookback, k_ext, n_tend, hold_bars, stop_sigma):
    close = df["close"]
    ind = indicators(df, n_lookback, k_ext, n_tend, hold_bars, stop_sigma)

    extension_cond = ind["dd"] < ind["thresh"]
    regime_cond = close > ind["sma_tend"]
    exhaustion_cond = ind["exhaustion"] > 0.5

    valid = ind["sigma"].notna() & ind["sma_tend"].notna() & ind["dd"].notna()

    entry_signal = extension_cond & regime_cond & exhaustion_cond & valid
    entries = entry_signal.shift(1, fill_value=False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1
    entry_price = np.nan
    target_price = np.nan
    stop_price = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    target_arr = ind["target_level"].to_numpy()
    sigma_arr = ind["sigma"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(target_price)) and close_arr[i] >= target_price
            hit_stop = (not np.isnan(stop_price)) and close_arr[i] <= stop_price
            hit_time = bars_held >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_pos = False
                entry_idx = -1
                entry_price = np.nan
                target_price = np.nan
                stop_price = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_idx = i
            entry_price = close_arr[i]
            # target_level was computed as of the signal bar (i-1); use value aligned at i
            t_val = target_arr[i]
            target_price = t_val if not np.isnan(t_val) else np.nan
            s_val = sigma_arr[i]
            stop_price = (
                entry_price - stop_sigma * s_val * entry_price
                if not np.isnan(s_val)
                else np.nan
            )

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits