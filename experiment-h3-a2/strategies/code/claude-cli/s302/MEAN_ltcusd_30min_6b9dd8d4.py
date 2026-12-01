import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (10, 60, "int"),
    "k_panic": (1.3, 3.5, "float"),
    "hold_max": (3, 30, "int"),
    "stop_frac": (0.1, 1.0, "float"),
}


def indicators(df, vol_win, k_panic, hold_max, stop_frac):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_med = rango.rolling(vol_win, min_periods=vol_win).mean()
    vol_med = volume.rolling(vol_win, min_periods=vol_win).mean()

    rango_safe = rango.replace(0, np.nan)
    close_pos = (close - low) / rango_safe

    es_panico = (
        (rango > k_panic * rango_med)
        & (close < open_)
        & (close_pos <= 0.25)
    ).fillna(False)

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_med"] = rango_med
    out["vol_med"] = vol_med
    out["close_pos"] = close_pos
    out["es_panico"] = es_panico
    out["midpoint"] = midpoint
    out["volume"] = volume
    return out


def generate_signals(df, vol_win, k_panic, hold_max, stop_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    ind = indicators(df, vol_win, k_panic, hold_max, stop_frac)
    es_panico = ind["es_panico"]

    # Barra de pánico en t-1 (ya cerrada), barra actual t es la de confirmación/entrada
    panic_prev = es_panico.shift(1).fillna(False)
    panic_low_prev = low.shift(1)
    panic_high_prev = high.shift(1)
    panic_vol_prev = volume.shift(1)
    panic_mid_prev = ((high.shift(1) + low.shift(1)) / 2.0)
    panic_range_prev = (high.shift(1) - low.shift(1))

    contraccion_vol = volume < panic_vol_prev
    no_nuevo_minimo = close >= panic_low_prev

    entries = (panic_prev & contraccion_vol & no_nuevo_minimo).fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    panic_mid_arr = panic_mid_prev.to_numpy()
    panic_low_arr = panic_low_prev.to_numpy()
    panic_range_arr = panic_range_prev.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_mid = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] >= target_mid
            hit_stop = close_arr[i] < stop_level
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_mid = np.nan
                stop_level = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_mid = panic_mid_arr[i]
            stop_level = panic_low_arr[i] - stop_frac * panic_range_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits