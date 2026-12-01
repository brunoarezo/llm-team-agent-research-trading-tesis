import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "exp_mult": (1.1, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, exp_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    sma = s.rolling(z_n, min_periods=z_n).mean()
    std = s.rolling(z_n, min_periods=z_n).std()
    z = (s - sma) / std

    range_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    range_b = (df_b["high"] - df_b["low"]) / df_b["close"]

    med_range_a = range_a.rolling(z_n, min_periods=z_n).median()
    med_range_b = range_b.rolling(z_n, min_periods=z_n).median()

    expansion_a = range_a > (exp_mult * med_range_a)
    expansion_b = range_b > (exp_mult * med_range_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["range_a"] = range_a
    out["range_b"] = range_b
    out["med_range_a"] = med_range_a
    out["med_range_b"] = med_range_b
    out["expansion_a"] = expansion_a
    out["expansion_b"] = expansion_b

    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, exp_mult, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, exp_mult, hold_max)
    z = ind["z"]
    expansion_a = ind["expansion_a"]
    expansion_b = ind["expansion_b"]

    valid = z.notna()

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    exp_a_vals = expansion_a.values
    exp_b_vals = expansion_b.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            # Spread BARATO -> largo (comprar A / vender B): z muy negativo + expansión en B
            if zi < -z_in and exp_b_vals[i]:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            # Spread CARO -> corto: z muy positivo + expansión en A
            elif zi > z_in and exp_a_vals[i]:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto