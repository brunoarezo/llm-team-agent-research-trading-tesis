import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "k_ext": (0.5, 3.0, "float"),
    "pos_cierre": (0.4, 0.9, "float"),
    "k_vol": (1.0, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_atr, k_ext, pos_cierre, k_vol, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    rng = high - low
    close_pos = (close - low) / rng.replace(0, np.nan)

    vol_media = volume.rolling(window=n_atr, min_periods=n_atr).mean()
    vol_ratio = volume / vol_media.replace(0, np.nan)

    ext_threshold = prev_close - k_ext * atr
    ext_dist = prev_close - low - k_ext * atr  # >0 si low rompe el umbral

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio
    out["ext_threshold"] = ext_threshold
    out["ext_dist"] = ext_dist
    out["prev_close"] = prev_close
    return out


def generate_signals(df, n_atr, k_ext, pos_cierre, k_vol, hold_max):
    ind = indicators(df, n_atr, k_ext, pos_cierre, k_vol, hold_max)

    cond_ext = df["low"] < ind["ext_threshold"]
    cond_close_pos = ind["close_pos"] > pos_cierre
    cond_vol = ind["vol_ratio"] > k_vol

    valid = ind["atr"].notna() & ind["close_pos"].notna() & ind["vol_ratio"].notna()

    entries = cond_ext & cond_close_pos & cond_vol & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    prev_close = ind["prev_close"].to_numpy()
    entry_positions = np.flatnonzero(entries.to_numpy())

    in_position = False
    target = np.nan
    bars_held = 0
    entry_idx = -1

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            reached_target = (not np.isnan(target)) and close[i] >= target
            timed_out = bars_held >= hold_max
            if reached_target or timed_out:
                exits_arr[i] = True
                in_position = False
                target = np.nan
                bars_held = 0
                entry_idx = -1

        if (not in_position) and entries_arr[i]:
            in_position = True
            target = prev_close[i]
            bars_held = 0
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits