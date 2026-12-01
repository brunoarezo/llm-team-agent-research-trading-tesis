import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=n_z, min_periods=n_z).mean()
    spread_std = spread.rolling(window=n_z, min_periods=n_z).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max)
    z = ind["zscore"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if not math.isnan(zi):
                if zi <= -z_in:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_trade = 0
                elif zi >= z_in:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            reverted = (not math.isnan(zi)) and (abs(zi) <= z_out)
            timed_out = bars_in_trade >= hold_max

            if position == 1 and (reverted or timed_out):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_trade = 0
            elif position == -1 and (reverted or timed_out):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto