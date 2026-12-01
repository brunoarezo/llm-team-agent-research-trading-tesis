import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 6, "int"),
    "vol_window": (100, 300, "int"),
    "z": (1.0, 3.0, "float"),
    "h": (4, 12, "int"),
    "m": (0.3, 0.9, "float"),
}


def indicators(df, k, vol_window, z, h, m):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    hour = df.index.hour

    hourly_ret = close.pct_change()

    window_return = close / close.shift(k) - 1.0

    vol_ref = hourly_ret.rolling(vol_window).std().shift(k)
    scaled_vol = vol_ref * np.sqrt(k)
    threshold = -z * scaled_vol

    rng = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / rng
    close_pos_in_range = close_pos_in_range.fillna(1.0)

    is_close_bar = pd.Series(hour == 20, index=df.index)
    is_entry_bar = pd.Series(hour == 21, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["window_return"] = window_return
    out["vol_ref"] = vol_ref
    out["scaled_vol"] = scaled_vol
    out["threshold"] = threshold
    out["close_pos_in_range"] = close_pos_in_range
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_entry_bar"] = is_entry_bar.astype(float)
    return out


def generate_signals(df, k, vol_window, z, h, m):
    ind = indicators(df, k, vol_window, z, h, m)
    close = df["close"]

    close_bar_signal = (
        ind["is_close_bar"].astype(bool)
        & (ind["window_return"] < ind["threshold"])
        & (ind["close_pos_in_range"] <= (1.0 / 3.0))
        & ind["window_return"].notna()
        & ind["threshold"].notna()
    )

    raw_entry = close_bar_signal.shift(1).fillna(False)
    entries_candidate = raw_entry & ind["is_entry_bar"].astype(bool)

    n = len(df)
    close_vals = close.to_numpy()
    window_ret_vals = ind["window_return"].to_numpy()
    entry_idx = np.flatnonzero(entries_candidate.to_numpy())

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    last_exit_i = -1
    for i in entry_idx:
        if i <= last_exit_i:
            continue

        entry_price = close_vals[i]
        adverse_move = entry_price * abs(window_ret_vals[i])
        target = entry_price + m * adverse_move

        max_j = min(i + h, n - 1)
        exit_i = max_j
        for j in range(i + 1, max_j + 1):
            if close_vals[j] >= target:
                exit_i = j
                break

        entries[i] = True
        exits[exit_i] = True
        last_exit_i = exit_i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits