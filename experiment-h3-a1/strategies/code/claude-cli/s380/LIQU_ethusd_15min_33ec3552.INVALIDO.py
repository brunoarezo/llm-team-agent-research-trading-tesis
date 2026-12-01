import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "v_mult": (1.2, 3.0, "float"),
    "hold_max": (4, 40, "int"),
    "k_stop": (1.0, 4.0, "float"),
}


def indicators(df, n_vol, k_sigma, v_mult, hold_max, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    vol_std = ret.rolling(n_vol, min_periods=n_vol).std()
    ret_norm = ret / vol_std

    vol_mean = volume.rolling(n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_mean

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_std"] = vol_std
    out["ret_norm"] = ret_norm
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    return out


def generate_signals(df, n_vol, k_sigma, v_mult, hold_max, k_stop):
    close = df["close"]
    ind = indicators(df, n_vol, k_sigma, v_mult, hold_max, k_stop)

    ret_norm = ind["ret_norm"]
    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos"]
    vol_std = ind["vol_std"]

    cond_drop = ret_norm < -k_sigma
    cond_vol = vol_ratio > v_mult
    cond_pos = close_pos < 0.25

    signal = (cond_drop & cond_vol & cond_pos).fillna(False)

    entries = signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    vol_std_vals = vol_std.to_numpy()

    for i in entry_idx:
        if i >= n:
            continue
        entry_price = close_vals[i]
        # referencia: close de la barra anterior a la señal (barra i-1,
        # ya que la señal se formó en la barra i-1 y la entrada ocurre en i)
        ref_idx = i - 1
        if ref_idx < 0:
            continue
        ref_close = close_vals[ref_idx]
        stop_sigma = vol_std_vals[ref_idx]
        if np.isnan(stop_sigma):
            stop_sigma = 0.0
        stop_price = entry_price * (1 - k_stop * stop_sigma)

        exit_j = None
        j_max = min(i + hold_max, n - 1)
        for j in range(i, j_max + 1):
            cj = close_vals[j]
            if cj > ref_close:
                exit_j = j
                break
            if cj < stop_price:
                exit_j = j
                break
        if exit_j is None:
            exit_j = j_max
        exits.iloc[exit_j] = True

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits