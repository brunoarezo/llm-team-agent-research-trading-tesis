import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "min_amplitude": (0.0005, 0.02, "float"),
    "hold_max": (5, 96, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, min_amplitude, hold_max):
    a = np.log(df_a["close"])
    b = np.log(df_b["close"])

    a_mean = a.rolling(lookback, min_periods=lookback).mean()
    b_mean = b.rolling(lookback, min_periods=lookback).mean()

    dev_a = a - a_mean
    dev_b = b - b_mean

    spread = dev_a - dev_b
    spread_std = spread.rolling(lookback, min_periods=lookback).std()

    z = spread / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = a
    out["log_b"] = b
    out["a_mean"] = a_mean
    out["b_mean"] = b_mean
    out["dev_a"] = dev_a
    out["dev_b"] = dev_b
    out["spread"] = spread
    out["spread_abs"] = spread.abs()
    out["spread_std"] = spread_std
    out["z"] = z

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, min_amplitude, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, min_amplitude, hold_max)
    z = ind["z"]
    spread_abs = ind["spread_abs"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    amp_vals = spread_abs.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        ampi = amp_vals[i]

        if np.isnan(zi) or np.isnan(ampi):
            continue

        if position == 0:
            long_cond = (zi < -entry_z) and (ampi > min_amplitude)
            short_cond = (zi > entry_z) and (ampi > min_amplitude)

            if long_cond and not short_cond:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_trade = 0
            elif short_cond and not long_cond:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if (abs(zi) < exit_z) or (bars_in_trade >= hold_max):
                salidas_largo.iat[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if (abs(zi) < exit_z) or (bars_in_trade >= hold_max):
                salidas_corto.iat[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto