import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (60, 600, "int"),
    "drop_bars": (2, 10, "int"),
    "z_drop": (1.5, 3.5, "float"),
    "stop_sigma": (0.5, 2.5, "float"),
    "hold_max": (6, 48, "int"),
}


def indicators(df, vol_window, drop_bars, z_drop, stop_sigma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    r = close / close.shift(1) - 1.0
    sigma = r.rolling(vol_window).std().shift(1)

    close_ref = close.shift(drop_bars)
    dd = (close / close_ref - 1.0) / (sigma * np.sqrt(drop_bars))

    low_roll = low.rolling(drop_bars).min()
    range_bar = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / range_bar

    is_bar_low = (low <= low_roll + 1e-12)
    exhaustion = (close_pos >= 0.66) & is_bar_low

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["dd"] = dd
    out["close_pos"] = close_pos
    out["low_roll"] = low_roll
    out["exhaustion"] = exhaustion.astype(float)
    out["close_ref"] = close_ref
    return out


def generate_signals(df, vol_window, drop_bars, z_drop, stop_sigma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, vol_window, drop_bars, z_drop, stop_sigma, hold_max)
    dd = ind["dd"]
    exhaustion = ind["exhaustion"] > 0.5
    sigma = ind["sigma"]
    low_roll = ind["low_roll"]
    close_ref = ind["close_ref"]

    drop_cond = dd <= -z_drop
    entry_signal = (drop_cond & exhaustion).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1
    target_price = np.nan
    stop_price = np.nan

    close_arr = close.values
    high_arr = high.values
    low_arr = low.values
    entry_sig_arr = entry_signal.values
    low_roll_arr = low_roll.values
    sigma_arr = sigma.values
    close_ref_arr = close_ref.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    pending_entry_price_level = None

    for t in range(n):
        if in_pos:
            bars_held = t - entry_idx
            exit_now = False
            if not np.isnan(target_price) and close_arr[t] >= target_price:
                exit_now = True
            if not exit_now and not np.isnan(stop_price) and close_arr[t] <= stop_price:
                exit_now = True
            if not exit_now and bars_held >= hold_max:
                exit_now = True
            if exit_now:
                exits_arr[t] = True
                in_pos = False
                entry_idx = -1
                target_price = np.nan
                stop_price = np.nan
            continue

        # not in position: check for entry trigger from previous bar's signal
        if t >= 1 and entry_sig_arr[t - 1]:
            # enter at open of this bar (handled by execution layer via entries flag on this bar)
            entries_arr[t] = True
            in_pos = True
            entry_idx = t
            target_price = close_ref_arr[t - 1]
            lr = low_roll_arr[t - 1]
            sg = sigma_arr[t - 1]
            if not np.isnan(lr) and not np.isnan(sg):
                stop_price = lr - stop_sigma * sg * close_arr[t]
            else:
                stop_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits