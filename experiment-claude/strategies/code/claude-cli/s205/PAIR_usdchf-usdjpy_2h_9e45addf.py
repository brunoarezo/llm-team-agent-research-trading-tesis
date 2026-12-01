import pandas as pd
import numpy as np

PARAM_SPACE = {
    "norm_n": (30, 150, "int"),
    "z_n": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, norm_n, z_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    norm_a = close_a / close_a.shift(norm_n)
    norm_b = close_b / close_b.shift(norm_n)

    spread = norm_a - norm_b

    spread_mean = spread.rolling(z_n).mean()
    spread_std = spread.rolling(z_n).std()
    z = (spread - spread_mean) / spread_std.replace(0, np.nan)

    std_median_long = spread_std.rolling(z_n * 4).median()
    compressed = spread_std < std_median_long

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["std_median_long"] = std_median_long
    out["compressed"] = compressed
    return out


def generate_signals(df_a, df_b, norm_n, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, norm_n, z_n, z_entry, z_exit, hold_max)
    z = ind["z"]
    compressed = ind["compressed"].fillna(False)

    valid = z.notna()

    raw_long_entry = (z < -z_entry) & compressed & valid
    raw_short_entry = (z > z_entry) & compressed & valid

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    raw_long = raw_long_entry.values
    raw_short = raw_short_entry.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if raw_long[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short[i]:
                ec[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            exit_cond = (abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if exit_cond:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_cond = (abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if exit_cond:
                sc[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto