import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_window": (10, 100, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, vol_window, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    recent_vol = log_ratio.rolling(window=vol_window, min_periods=vol_window).std()
    median_vol = recent_vol.rolling(window=250, min_periods=250).median()

    expansion = recent_vol > median_vol

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["recent_vol"] = recent_vol
    out["median_vol"] = median_vol
    out["expansion"] = expansion
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, vol_window, max_hold):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, vol_window, max_hold)
    z = ind["zscore"]
    expansion = ind["expansion"].fillna(False)

    valid = z.notna()

    cheap = valid & expansion & (z < -z_entry)
    expensive = valid & expansion & (z > z_entry)

    inside_band = valid & (z.abs() < z_exit)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    inside_arr = inside_band.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            if position != 0:
                bars_in_trade += 1
            continue

        if position == 1:
            bars_in_trade += 1
            if inside_arr[i] or bars_in_trade >= max_hold:
                sl[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if inside_arr[i] or bars_in_trade >= max_hold:
                sc[i] = True
                position = 0
                bars_in_trade = 0

        if position == 0:
            if cheap_arr[i]:
                el[i] = True
                position = 1
                bars_in_trade = 0
            elif expensive_arr[i]:
                ec[i] = True
                position = -1
                bars_in_trade = 0

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto