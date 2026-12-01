import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "push_len": (3, 12, "int"),
    "vol_len": (60, 240, "int"),
    "push_sd": (1.5, 3.0, "float"),
    "hold_max": (6, 48, "int"),
    "sl_sd": (2.0, 4.0, "float"),
}


def indicators(df, push_len, vol_len, push_sd, hold_max, sl_sd):
    close = df["close"]
    volume = df["volume"]

    ret1 = close.pct_change()

    push_ret = close.pct_change(periods=push_len)
    bar_sd = ret1.rolling(vol_len).std()
    push_sd_scaled = bar_sd * math.sqrt(push_len)

    vol_ma_push = volume.rolling(push_len).mean()
    vol_ma_base = volume.rolling(vol_len).mean()

    close_ma = close.rolling(vol_len).mean()

    out = pd.DataFrame(index=df.index)
    out["push_ret"] = push_ret
    out["push_sd_scaled"] = push_sd_scaled
    out["vol_ma_push"] = vol_ma_push
    out["vol_ma_base"] = vol_ma_base
    out["close_ma"] = close_ma
    return out


def generate_signals(df, push_len, vol_len, push_sd, hold_max, sl_sd):
    close = df["close"]

    ind = indicators(df, push_len, vol_len, push_sd, hold_max, sl_sd)

    push_ret = ind["push_ret"].shift(1)
    push_sd_scaled = ind["push_sd_scaled"].shift(1)
    vol_ma_push = ind["vol_ma_push"].shift(1)
    vol_ma_base = ind["vol_ma_base"].shift(1)
    close_ma = ind["close_ma"].shift(1)

    cond_push = push_ret < 0
    cond_magnitude = push_ret.abs() > (push_sd * push_sd_scaled)
    cond_no_confirmation = vol_ma_push <= vol_ma_base

    entries = cond_push & cond_magnitude & cond_no_confirmation
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    close_ma_vals = close_ma.to_numpy()
    push_sd_scaled_vals = push_sd_scaled.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        exit_pos = None
        for j in range(i + 1, min(i + hold_max + 1, n)):
            cum_ret = (close_vals[j] - entry_price) / entry_price
            sl_level = -sl_sd * push_sd_scaled_vals[i] if not np.isnan(push_sd_scaled_vals[i]) else np.nan

            recovered = (not np.isnan(close_ma_vals[j])) and (close_vals[j] >= close_ma_vals[j])
            stopped = (not np.isnan(sl_level)) and (cum_ret < sl_level)

            if recovered or stopped:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = min(i + hold_max, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits