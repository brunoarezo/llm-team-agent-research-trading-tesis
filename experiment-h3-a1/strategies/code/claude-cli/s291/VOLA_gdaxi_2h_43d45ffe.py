import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_mult": (1.2, 3.0, "float"),
    "centro_tol": (0.05, 0.35, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, rango_mult, centro_tol, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    rng = high - low

    close_pos = (close - low) / rng.replace(0, np.nan)
    centro_dist = (close_pos - 0.5).abs()

    vol_median = volume.shift(1).rolling(atr_n, min_periods=atr_n).median()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["range"] = rng
    out["close_pos"] = close_pos
    out["centro_dist"] = centro_dist
    out["vol_median"] = vol_median
    out["range_expand"] = rng > rango_mult * atr_prev
    out["centro_ok"] = centro_dist < centro_tol
    out["vol_ok"] = volume > vol_mult * vol_median
    return out


def generate_signals(df, atr_n, rango_mult, centro_tol, vol_mult, hold_max):
    ind = indicators(df, atr_n, rango_mult, centro_tol, vol_mult, hold_max)

    entry_raw = (
        ind["range_expand"]
        & ind["centro_ok"]
        & ind["vol_ok"]
        & ind["atr_prev"].notna()
        & ind["range"].notna()
        & ind["vol_median"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"].to_numpy()
    rng = ind["range"].to_numpy()
    entry_raw_arr = entry_raw.to_numpy()

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_raw_arr[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            normalized = (not np.isnan(atr[i])) and (not np.isnan(rng[i])) and (rng[i] < atr[i])
            if normalized or bars_held >= hold_max:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits