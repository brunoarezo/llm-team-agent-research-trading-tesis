import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caidas": (2, 6, "int"),
    "k_exp": (1.0, 2.0, "float"),
    "absorcion": (0.4, 0.8, "float"),
    "lookback_ref": (3, 10, "int"),
    "hold_max": (10, 48, "int"),
}


def indicators(df, n_caidas, k_exp, absorcion, lookback_ref, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    rng = high - low

    is_down = close < close.shift(1)
    down_streak = is_down.astype(int).groupby((~is_down).cumsum()).cumsum()

    rng_mean_seq = rng.rolling(n_caidas).mean()
    rng_mean_prev = rng.rolling(30).mean().shift(n_caidas)

    rng_ratio = rng_mean_seq / rng_mean_prev

    close_pos = np.where(rng > 0, (close - low) / rng, np.nan)
    close_pos = pd.Series(close_pos, index=df.index)

    close_max_ref = close.shift(n_caidas).rolling(lookback_ref).max()

    low_seq_min = low.rolling(n_caidas).min()

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["rng_mean_seq"] = rng_mean_seq
    out["rng_mean_prev"] = rng_mean_prev
    out["rng_ratio"] = rng_ratio
    out["close_pos"] = close_pos
    out["close_max_ref"] = close_max_ref
    out["low_seq_min"] = low_seq_min
    return out


def generate_signals(df, n_caidas, k_exp, absorcion, lookback_ref, hold_max):
    ind = indicators(df, n_caidas, k_exp, absorcion, lookback_ref, hold_max)
    close = df["close"]
    low = df["low"]

    seq_ok = ind["down_streak"] >= n_caidas
    expansion_ok = ind["rng_ratio"] > k_exp
    absorption_ok = ind["close_pos"] > absorcion

    setup = seq_ok & expansion_ok & absorption_ok
    entries = setup.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    close_max_ref_vals = ind["close_max_ref"].to_numpy()
    low_seq_min_vals = ind["low_seq_min"].to_numpy()

    in_position = False
    pos_entry_i = -1
    target = np.nan
    stop = np.nan

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                pos_entry_i = i
                target = close_max_ref_vals[i]
                stop = low_seq_min_vals[i]
        else:
            bars_held = i - pos_entry_i
            cond1 = (not np.isnan(target)) and (close_vals[i] > target)
            cond2 = bars_held >= hold_max
            cond3 = (not np.isnan(stop)) and (close_vals[i] < stop)
            if cond1 or cond2 or cond3:
                exits.iloc[i] = True
                in_position = False
                pos_entry_i = -1
                target = np.nan
                stop = np.nan

    return entries, exits