import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, vol_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()

    zscore = (spread - mean) / std

    std_median_250 = std.rolling(window=250, min_periods=max(2, int(z_n))).median()
    vol_ratio = std / std_median_250

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "std_median_250": std_median_250,
            "vol_ratio": vol_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, vol_cap, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, vol_cap, hold_max)

    z = ind["zscore"]
    z_prev = z.shift(1)
    vol_ok = ind["vol_ratio"] <= vol_cap

    valid = z.notna() & z_prev.notna() & vol_ok

    # Cruce hacia abajo de -z_entrada: spread barato -> largo el spread
    long_entry_raw = valid & (z < -z_entrada) & (z_prev >= -z_entrada)

    # Cruce hacia arriba de +z_entrada: spread caro -> corto el spread
    short_entry_raw = valid & (z > z_entrada) & (z_prev <= z_entrada)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    long_entry_vals = long_entry_raw.values
    short_entry_vals = short_entry_raw.values

    position = 0  # 0: flat, 1: largo spread, -1: corto spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if position == 1:
            bars_in_pos += 1
            z_ok = not np.isnan(zi)
            reverted = z_ok and (zi >= -z_salida)
            timed_out = bars_in_pos >= hold_max
            if reverted or timed_out:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            z_ok = not np.isnan(zi)
            reverted = z_ok and (zi <= z_salida)
            timed_out = bars_in_pos >= hold_max
            if reverted or timed_out:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if long_entry_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short