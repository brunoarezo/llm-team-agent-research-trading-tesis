import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 80, "int"),
    "hold_bars": (3, 20, "int"),
    "k_calm": (1.0, 4.0, "float"),
    "calm_window": (2, 10, "int"),
    "calm_ref": (50, 200, "int"),
}


def indicators(df, ma_len, hold_bars, k_calm, calm_window, calm_ref):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    rel_range = (high - low) / close.shift(1)
    recent_calm = rel_range.rolling(calm_window, min_periods=calm_window).mean()
    ref_calm = rel_range.rolling(calm_ref, min_periods=calm_ref).mean()

    dow_prev = df.index.to_series().shift(1).dt.dayofweek

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["rel_range"] = rel_range
    out["recent_calm"] = recent_calm
    out["ref_calm"] = ref_calm
    out["calm_ratio"] = recent_calm / ref_calm
    out["dow_prev"] = dow_prev
    out["above_sma"] = close > sma
    return out


def generate_signals(df, ma_len, hold_bars, k_calm, calm_window, calm_ref):
    close = df["close"]

    ind = indicators(df, ma_len, hold_bars, k_calm, calm_window, calm_ref)

    sma = ind["sma"]
    calm_ratio = ind["calm_ratio"]
    dow_prev = ind["dow_prev"]

    structure_ok = close > sma
    calm_ok = calm_ratio <= k_calm
    day_ok = dow_prev.isin([1, 2, 3])  # martes, miércoles, jueves (barra previa cerrada)

    valid = structure_ok & calm_ok & sma.notna() & calm_ratio.notna() & dow_prev.notna()

    entries = day_ok & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()

    in_position = False
    position_end = -1

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy().copy()

    for i in range(n):
        if in_position:
            structure_break = (not np.isnan(sma_vals[i])) and close_vals[i] < sma_vals[i]
            time_exit = i >= position_end
            if structure_break or time_exit:
                exits_arr[i] = True
                in_position = False
            if entries_arr[i] and in_position:
                # already in a position, ignore new entry signal
                entries_arr[i] = False
        if (not in_position) and entries_arr[i]:
            in_position = True
            position_end = i + hold_bars

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits