import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_drop": (2, 8, "int"),
    "n_vol": (10, 40, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_drop, n_vol, k_sigma, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret1 = close.pct_change()
    ret_ndrop = close.pct_change(n_drop)
    vol_ret = ret1.rolling(n_vol).std()

    drop_threshold = -k_sigma * vol_ret

    vol_mean = volume.rolling(n_vol).mean()
    vol_max_roll = volume.rolling(n_vol).max()

    vol_prev = volume.shift(1)
    vol_max_prev_roll = vol_max_roll.shift(1)
    vol_mean_prev_roll = vol_mean.shift(1)

    was_spike = (vol_prev >= vol_max_prev_roll).astype(float)
    normalized_now = (volume < vol_mean).astype(float)

    close_ma = close.rolling(n_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_ndrop"] = ret_ndrop
    out["drop_threshold"] = drop_threshold
    out["vol_ret"] = vol_ret
    out["volume"] = volume
    out["vol_mean"] = vol_mean
    out["vol_prev"] = vol_prev
    out["vol_max_prev_roll"] = vol_max_prev_roll
    out["was_spike"] = was_spike
    out["normalized_now"] = normalized_now
    out["close_ma"] = close_ma
    return out


def generate_signals(df, n_drop, n_vol, k_sigma, hold_bars):
    ind = indicators(df, n_drop, n_vol, k_sigma, hold_bars)
    close = df["close"]

    cond_a = ind["ret_ndrop"] < ind["drop_threshold"]
    cond_b = ind["was_spike"] == 1.0
    cond_c = ind["normalized_now"] == 1.0

    valid = ind["ret_ndrop"].notna() & ind["drop_threshold"].notna() & \
        ind["vol_max_prev_roll"].notna() & ind["vol_mean"].notna() & \
        ind["close_ma"].notna()

    entries = (cond_a & cond_b & cond_c & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    close_ma_vals = ind["close_ma"].to_numpy()

    for i in entry_idx:
        exit_i = None
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if not np.isnan(close_ma_vals[j]) and close_vals[j] > close_ma_vals[j]:
                exit_i = j
                break
        if exit_i is None:
            exit_i = min(i + hold_bars, n - 1)
        exits.iloc[exit_i] = True

    return entries, exits