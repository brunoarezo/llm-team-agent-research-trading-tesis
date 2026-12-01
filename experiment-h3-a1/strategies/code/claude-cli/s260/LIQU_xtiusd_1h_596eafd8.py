import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (12, 16, "int"),
    "n_horas": (1, 4, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "hold_bars": (2, 12, "int"),
    "sl_mult": (1.0, 3.5, "float"),
}


def indicators(df, h_ini, n_horas, k_sigma, hold_bars, sl_mult):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol_100 = ret.rolling(window=100, min_periods=20).std()

    hour = pd.Series(df.index.hour, index=df.index)
    window_hours = [(h_ini + i) % 24 for i in range(n_horas)]
    in_window = hour.isin(window_hours)

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    drop_magnitude = (-ret).where(ret < 0, 0.0)
    threshold = k_sigma * vol_100
    exceeds_threshold = drop_magnitude > threshold

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_100"] = vol_100
    out["in_window"] = in_window.astype(float)
    out["close_pos_in_range"] = close_pos_in_range
    out["drop_magnitude"] = drop_magnitude
    out["threshold"] = threshold
    out["exceeds_threshold"] = exceeds_threshold.astype(float)
    return out


def generate_signals(df, h_ini, n_horas, k_sigma, hold_bars, sl_mult):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, h_ini, n_horas, k_sigma, hold_bars, sl_mult)

    in_window = ind["in_window"] > 0.5
    lower_third = ind["close_pos_in_range"] <= (1.0 / 3.0)
    is_negative = ind["ret"] < 0
    exceeds = ind["exceeds_threshold"] > 0.5

    entry_signal = in_window & is_negative & exceeds & lower_third
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    entry_sig_vals = entry_signal.values
    drop_mag_vals = ind["drop_magnitude"].values

    in_position = False
    entry_idx = -1
    prev_close_before_drop = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = close_vals[i] >= prev_close_before_drop
            stopped = low_vals[i] <= stop_price
            timed_out = bars_held >= hold_bars

            if recovered or stopped or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
            continue

        if entry_sig_vals[i] and i >= 1:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            prev_close_before_drop = close_vals[i - 1]
            drop_mag = drop_mag_vals[i]
            stop_price = close_vals[i] * (1.0 - sl_mult * drop_mag)

    return entries, exits