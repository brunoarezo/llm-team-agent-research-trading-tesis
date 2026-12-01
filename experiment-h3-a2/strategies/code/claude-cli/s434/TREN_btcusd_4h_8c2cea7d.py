import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vwm_bars": (20, 150, "int"),
    "entry_buffer": (0.0, 0.015, "float"),
    "exit_buffer": (0.0, 0.02, "float"),
    "confirm_bars": (1, 5, "int"),
    "max_hold": (40, 260, "int"),
}


def _vwm(df, vwm_bars):
    pv = df["close"] * df["volume"]
    sum_pv = pv.rolling(vwm_bars, min_periods=vwm_bars).sum()
    sum_v = df["volume"].rolling(vwm_bars, min_periods=vwm_bars).sum()
    vwm = sum_pv / sum_v.replace(0.0, np.nan)
    return vwm


def indicators(df, vwm_bars, entry_buffer, exit_buffer, confirm_bars, max_hold):
    vwm = _vwm(df, vwm_bars)

    half = max(vwm_bars // 2, 1)
    vwm_half_ago = vwm.shift(half)
    vwm_rising = vwm > vwm_half_ago

    upper_band = vwm * (1.0 + entry_buffer)
    lower_band = vwm * (1.0 - exit_buffer)

    below_lower = df["close"] < lower_band
    below_count = below_lower.rolling(confirm_bars, min_periods=confirm_bars).sum()

    out = pd.DataFrame(index=df.index)
    out["vwm"] = vwm
    out["vwm_half_ago"] = vwm_half_ago
    out["vwm_rising"] = vwm_rising.astype(float)
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    out["below_lower_count"] = below_count
    return out


def generate_signals(df, vwm_bars, entry_buffer, exit_buffer, confirm_bars, max_hold):
    ind = indicators(df, vwm_bars, entry_buffer, exit_buffer, confirm_bars, max_hold)

    valid = ind["vwm"].notna() & ind["vwm_half_ago"].notna()

    entries = valid & (df["close"] > ind["upper_band"]) & (ind["vwm_rising"] > 0.5)

    confirm_exit = ind["below_lower_count"] >= confirm_bars
    confirm_exit = confirm_exit.fillna(False) & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entries_arr = entries.to_numpy()
    confirm_exit_arr = confirm_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if confirm_exit_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits