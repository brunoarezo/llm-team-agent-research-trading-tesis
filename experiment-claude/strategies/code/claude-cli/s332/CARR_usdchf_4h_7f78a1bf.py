import pandas as pd
import numpy as np

PARAM_SPACE = {
    "band_window": (10, 60, "int"),
    "k_band": (1.2, 3.0, "float"),
    "close_pos_min": (0.2, 0.7, "float"),
    "carry_window": (10, 80, "int"),
    "k_stop": (0.5, 2.5, "float"),
}


def indicators(df, band_window, k_band, close_pos_min, carry_window, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    m = close.rolling(band_window).mean()
    sd = close.rolling(band_window).std()
    lower_band = m - k_band * sd

    eps = 1e-12
    close_pos = (close - low) / (high - low + eps)

    carry_ref = close.shift(carry_window)

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["close_pos"] = close_pos
    out["carry_ref"] = carry_ref
    return out


def generate_signals(df, band_window, k_band, close_pos_min, carry_window, k_stop):
    close = df["close"]

    ind = indicators(df, band_window, k_band, close_pos_min, carry_window, k_stop)
    m = ind["m"]
    sd = ind["sd"]
    lower_band = ind["lower_band"]
    close_pos = ind["close_pos"]
    carry_ref = ind["carry_ref"]

    valid = m.notna() & sd.notna() & carry_ref.notna()

    cond_band = close <= lower_band
    cond_absorb = close_pos >= close_pos_min
    cond_structure = close >= carry_ref

    entries = valid & cond_band & cond_absorb & cond_structure
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    m_vals = m.to_numpy()
    sd_vals = sd.to_numpy()
    entries_vals = entries.to_numpy()

    hold_max = 40  # se define implícitamente vía k_stop/estructura; se fija como constante interna

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_sd = np.nan

    exits_vals = np.zeros(n, dtype=bool)

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            stop_price = entry_price - k_stop * entry_sd
            hit_mean = close_vals[t] >= m_vals[t] if not np.isnan(m_vals[t]) else False
            hit_stop = close_vals[t] <= stop_price if not np.isnan(stop_price) else False
            hit_time = bars_held >= hold_max

            if hit_mean or hit_stop or hit_time:
                exits_vals[t] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_sd = np.nan
                continue

        if not in_position and entries_vals[t]:
            in_position = True
            entry_idx = t
            entry_price = close_vals[t]
            entry_sd = sd_vals[t]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits