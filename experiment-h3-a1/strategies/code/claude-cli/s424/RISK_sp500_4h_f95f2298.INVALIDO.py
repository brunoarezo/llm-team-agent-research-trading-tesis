import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_fast": (4, 24, "int"),
    "vol_slow": (40, 200, "int"),
    "ratio_min": (1.2, 3.5, "float"),
    "hold_bars": (4, 48, "int"),
    "exit_ratio": (0.8, 1.5, "float"),
}


def indicators(df, vol_fast, vol_slow, ratio_min, hold_bars, exit_ratio):
    close = df["close"]
    returns = close.pct_change()

    vol_fast_s = returns.rolling(vol_fast, min_periods=vol_fast).std()
    vol_slow_s = returns.rolling(vol_slow, min_periods=vol_slow).std()

    ratio = vol_fast_s / vol_slow_s
    vol_fast_delta = vol_fast_s.diff()

    out = pd.DataFrame(index=df.index)
    out["returns"] = returns
    out["vol_fast"] = vol_fast_s
    out["vol_slow"] = vol_slow_s
    out["ratio"] = ratio
    out["vol_fast_delta"] = vol_fast_delta
    return out


def generate_signals(df, vol_fast, vol_slow, ratio_min, hold_bars, exit_ratio):
    ind = indicators(df, vol_fast, vol_slow, ratio_min, hold_bars, exit_ratio)
    ratio = ind["ratio"]
    vol_fast_delta = ind["vol_fast_delta"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condición de entrada: cociente de volatilidades por encima del umbral
    # Y la volatilidad rápida ya dejó de crecer (pico de ejecución forzada pasado).
    ratio_above = ratio > ratio_min
    fast_vol_turning_down = vol_fast_delta < 0
    raw_entry = (ratio_above & fast_vol_turning_down).fillna(False).to_numpy()

    ratio_vals = ratio.to_numpy()
    in_position = False
    bars_in_trade = 0
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        r = ratio_vals[i]
        r_valid = not np.isnan(r)

        if in_position:
            bars_in_trade += 1
            time_exit = bars_in_trade >= hold_bars
            dealloc_exit = r_valid and (r < exit_ratio)
            if time_exit or dealloc_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if raw_entry[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits