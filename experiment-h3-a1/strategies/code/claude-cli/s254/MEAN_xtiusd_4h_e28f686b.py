import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_rango": (1.2, 3.5, "float"),
    "k_vol": (1.2, 3.5, "float"),
    "hold_max": (2, 20, "int"),
    "ma_n": (20, 80, "int"),
}


def indicators(df, atr_n, k_rango, k_vol, hold_max, ma_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado hasta la barra anterior (excluye la barra de shock actual)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = high - low
    vol_median = volume.rolling(50, min_periods=50).median().shift(1)

    range_ratio = bar_range / atr
    vol_ratio = volume / vol_median

    rango_barra = high - low
    close_pos = (close - low) / rango_barra.replace(0, np.nan)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    midpoint = low + 0.5 * rango_barra

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["ma"] = ma
    out["midpoint"] = midpoint
    out["shock_low"] = low
    out["shock_high"] = high
    return out


def generate_signals(df, atr_n, k_rango, k_vol, hold_max, ma_n):
    ind = indicators(df, atr_n, k_rango, k_vol, hold_max, ma_n)
    close = df["close"]
    n = len(df)

    is_shock = (
        (ind["range_ratio"] > k_rango)
        & (ind["vol_ratio"] > k_vol)
        & (ind["close_pos"] < 0.33)
        & (close < ind["ma"])
    )
    # La condición de shock se evalúa sobre la barra t-1; la entrada ocurre en t.
    shock_prev = is_shock.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    shock_low = np.nan
    shock_midpoint = np.nan
    stop_level = np.nan
    atr_at_entry = np.nan

    shock_low_arr = ind["shock_low"].values
    shock_high_arr = ind["shock_high"].values
    midpoint_arr = ind["midpoint"].values
    atr_arr = ind["atr"].values
    close_arr = close.values
    shock_prev_arr = shock_prev.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if close_arr[i] > shock_midpoint:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not np.isnan(stop_level) and close_arr[i] < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                shock_low = np.nan
                shock_midpoint = np.nan
                stop_level = np.nan
                atr_at_entry = np.nan
            continue

        if shock_prev_arr[i] and not np.isnan(atr_arr[i - 1] if i > 0 else np.nan):
            # atr correspondiente a la barra de shock (t-1) se referencia con index i-1
            atr_shock = atr_arr[i - 1] if i > 0 else np.nan
            if not np.isnan(atr_shock):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                shock_low = shock_low_arr[i - 1]
                shock_midpoint = midpoint_arr[i - 1]
                stop_level = shock_low - 0.25 * atr_shock
                atr_at_entry = atr_shock

    return entries, exits