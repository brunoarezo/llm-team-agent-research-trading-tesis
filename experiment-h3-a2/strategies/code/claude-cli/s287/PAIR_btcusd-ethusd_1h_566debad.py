import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (4, 48, "int"),
}


def _build_frame(df_a, df_b, lookback):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    r = np.log(close_a) - np.log(close_b)
    mean_r = r.rolling(lookback).mean().shift(1)
    std_r = r.rolling(lookback).std().shift(1)
    z = (r - mean_r) / std_r

    is_weekend = pd.Series(common_idx.dayofweek, index=common_idx).isin([5, 6])

    out = pd.DataFrame(index=common_idx)
    out["r"] = r
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    out["is_weekend"] = is_weekend
    return out


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    return _build_frame(df_a, df_b, lookback)


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    data = _build_frame(df_a, df_b, lookback)
    idx = data.index
    n = len(idx)

    z = data["z"].values
    is_weekend = data["is_weekend"].values
    dow = idx.dayofweek.values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        valid = not np.isnan(zi)

        # Determine if this is the last bar of the weekend segment
        # (current bar is Sunday and next bar is not weekend, or last bar overall / next bar starts a new week)
        is_last_weekend_bar = False
        if is_weekend[i] and dow[i] == 6:
            if i == n - 1 or not is_weekend[i + 1]:
                is_last_weekend_bar = True

        if position != 0:
            bars_in_pos += 1

        if position == 1:
            exit_signal = valid and abs(zi) <= exit_z
            timeout = bars_in_pos >= hold_max
            forced = is_last_weekend_bar
            if exit_signal or timeout or forced:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            exit_signal = valid and abs(zi) <= exit_z
            timeout = bars_in_pos >= hold_max
            forced = is_last_weekend_bar
            if exit_signal or timeout or forced:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0 and valid and is_weekend[i]:
            if zi < -entry_z:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto