import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 48, "int"),
    "vol_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (6, 24, "int"),
}


def indicators(df_a, df_b, k, vol_n, z_in, z_out, hold_max):
    k = int(k)
    vol_n = int(vol_n)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    r_a = log_a - log_a.shift(k)
    r_b = log_b - log_b.shift(k)

    spread = r_b - r_a

    vol = spread.rolling(vol_n).std().shift(1)

    z = spread / vol

    abs_spread = spread.abs()
    abs_spread_prev = abs_spread.shift(1)
    contracting = abs_spread < abs_spread_prev

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["spread"] = spread
    out["vol"] = vol
    out["z"] = z
    out["contracting"] = contracting

    return out


def generate_signals(df_a, df_b, k, vol_n, z_in, z_out, hold_max):
    k = int(k)
    vol_n = int(vol_n)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, k, vol_n, z_in, z_out, hold_max)
    z = ind["z"]
    contracting = ind["contracting"]

    valid = z.notna()

    raw_long_entry = (z < -z_in) & contracting & valid
    raw_short_entry = (z > z_in) & contracting & valid

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi)

        if position == 0:
            if raw_long_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_signal = zi_valid and (abs(zi) < z_out)
            exit_time = bars_in_pos >= hold_max

            if position == 1 and (exit_signal or exit_time):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (exit_signal or exit_time):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto