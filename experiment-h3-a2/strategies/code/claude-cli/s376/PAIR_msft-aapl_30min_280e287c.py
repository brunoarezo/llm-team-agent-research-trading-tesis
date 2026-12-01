import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (10, 80, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "vol_len": (20, 150, "int"),
    "hold_max": (4, 60, "int"),
}


def _compute(df_a, df_b, z_len, vol_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(z_len).mean()
    std = log_ratio.rolling(z_len).std()

    zscore = (log_ratio - mean) / std.replace(0, np.nan)

    vol_median = std.rolling(vol_len).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["vol_median"] = vol_median
    return out


def indicators(df_a, df_b, z_len, z_in, z_out, vol_len, hold_max):
    return _compute(df_a, df_b, z_len, vol_len)


def generate_signals(df_a, df_b, z_len, z_in, z_out, vol_len, hold_max):
    ind = _compute(df_a, df_b, z_len, vol_len)

    z = ind["zscore"]
    std = ind["std"]
    vol_median = ind["vol_median"]

    vol_ok = std > vol_median

    cheap = (z < -z_in) & vol_ok  # spread barato -> largo spread
    expensive = (z > z_in) & vol_ok  # spread caro -> corto spread
    inside_band = z.abs() < z_out

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    valid = z.notna() & std.notna() & vol_median.notna()

    for i in range(n):
        if not valid.iloc[i]:
            continue

        if position == 0:
            if cheap.iloc[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif expensive.iloc[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if inside_band.iloc[i] or bars_in_trade >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if inside_band.iloc[i] or bars_in_trade >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto