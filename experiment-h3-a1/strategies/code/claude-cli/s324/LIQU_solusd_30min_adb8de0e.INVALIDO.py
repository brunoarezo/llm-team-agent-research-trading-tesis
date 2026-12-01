import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_pct": (0.005, 0.04, "float"),
    "vol_mult": (1.3, 4.0, "float"),
    "vol_window": (48, 144, "int"),
    "cuartil": (0.15, 0.45, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, caida_pct, vol_mult, vol_window, cuartil, hold_max):
    ret = df["close"] / df["open"] - 1.0
    vol_avg = df["volume"].rolling(vol_window, min_periods=vol_window).mean()
    vol_ratio = df["volume"] / vol_avg

    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng
    close_pos = close_pos.fillna(1.0)

    midpoint = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["midpoint"] = midpoint
    return out


def generate_signals(df, caida_pct, vol_mult, vol_window, cuartil, hold_max):
    ind = indicators(df, caida_pct, vol_mult, vol_window, cuartil, hold_max)

    cond_caida = ind["ret"] < -caida_pct
    cond_volumen = ind["vol_ratio"] > vol_mult
    cond_capitulacion = ind["close_pos"] <= cuartil

    entries = (cond_caida & cond_volumen & cond_capitulacion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = df["close"].to_numpy()
    mid_vals = ind["midpoint"].to_numpy()

    for i in entry_idx:
        target_mid = mid_vals[i]
        limit = min(i + hold_max, n - 1)
        exit_pos = limit
        for j in range(i + 1, limit + 1):
            if close_vals[j] > target_mid:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits