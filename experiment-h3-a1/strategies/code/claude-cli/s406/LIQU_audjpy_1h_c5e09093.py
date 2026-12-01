import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 8, "int"),
    "franja_horas": (1, 6, "int"),
    "vol_frac": (0.3, 0.95, "float"),
    "vol_len": (20, 250, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, hora_ini, franja_horas, vol_frac, vol_len, hold_bars):
    hours = df.index.hour
    hora_fin = (hora_ini + franja_horas) % 24

    if hora_ini <= hora_fin:
        in_window = (hours >= hora_ini) & (hours < hora_fin)
    else:
        in_window = (hours >= hora_ini) | (hours < hora_fin)
    in_window = pd.Series(in_window, index=df.index)

    vol_avg = df["volume"].rolling(window=vol_len, min_periods=vol_len).mean()
    vol_ratio = df["volume"] / vol_avg

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / rng

    prev_low = df["low"].shift(1)
    below_prev_low = df["close"] < prev_low

    lower_third = close_pos_in_range <= (1.0 / 3.0)

    downshift = (below_prev_low | lower_third).astype(float)

    out = pd.DataFrame(index=df.index)
    out["in_window"] = in_window.astype(float)
    out["vol_ratio"] = vol_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["downshift"] = downshift

    return out


def generate_signals(df, hora_ini, franja_horas, vol_frac, vol_len, hold_bars):
    ind = indicators(df, hora_ini, franja_horas, vol_frac, vol_len, hold_bars)

    in_window = ind["in_window"] > 0.5
    vol_ratio = ind["vol_ratio"]
    downshift = ind["downshift"] > 0.5

    illiquid = vol_ratio < vol_frac

    entries = (in_window & illiquid & downshift).fillna(False)

    prev_close_at_entry = df["close"].shift(1)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    n = len(df)
    close_vals = df["close"].values
    prev_close_vals = prev_close_at_entry.values

    for i in entry_idx:
        ref_close = prev_close_vals[i]
        if np.isnan(ref_close):
            continue
        max_j = min(i + hold_bars, n - 1)
        exit_j = max_j
        for j in range(i + 1, max_j + 1):
            if close_vals[j] > ref_close:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits