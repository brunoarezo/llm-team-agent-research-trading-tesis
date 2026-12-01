import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "absorb_frac": (0.4, 0.9, "float"),
    "exit_atr": (0.5, 3.0, "float"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, atr_len, drop_atr, vol_mult, absorb_frac, exit_atr):
    atr = _atr(df, atr_len)
    vol_sma = df["volume"].rolling(atr_len, min_periods=atr_len).mean()

    prev_close = df["close"].shift(1)
    drop_dist = prev_close - df["low"]
    drop_atr_ratio = drop_dist / atr.replace(0, np.nan)

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / bar_range

    rolling_low = df["low"].rolling(atr_len, min_periods=atr_len).min()
    is_local_low = (df["low"] <= rolling_low)

    vol_ratio = df["volume"] / vol_sma.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_sma"] = vol_sma
    out["drop_atr_ratio"] = drop_atr_ratio
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio
    out["is_local_low"] = is_local_low.astype(float)
    return out


def generate_signals(df, atr_len, drop_atr, vol_mult, absorb_frac, exit_atr):
    ind = indicators(df, atr_len, drop_atr, vol_mult, absorb_frac, exit_atr)

    cond_drop = ind["drop_atr_ratio"] >= drop_atr
    cond_vol = ind["vol_ratio"] >= vol_mult
    cond_absorb = ind["close_pos"] >= absorb_frac
    cond_local_low = ind["is_local_low"] >= 0.5

    valid = ind["atr"].notna() & ind["vol_sma"].notna()

    entries = cond_drop & cond_vol & cond_absorb & cond_local_low & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    max_hold = 24

    for i in entry_idx:
        atr_at_entry = atr_vals[i]
        if not np.isfinite(atr_at_entry):
            continue
        target = close_vals[i] + exit_atr * atr_at_entry
        stop_low = low_vals[i]

        exit_pos = None
        last_j = min(i + max_hold, n - 1)
        for j in range(i + 1, n):
            if close_vals[j] >= target or close_vals[j] < stop_low:
                exit_pos = j
                break
            if j >= last_j:
                exit_pos = j
                break
        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    return entries, exits