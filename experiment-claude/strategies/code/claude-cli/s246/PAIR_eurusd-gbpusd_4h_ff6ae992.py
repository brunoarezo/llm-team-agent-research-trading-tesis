import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_norm": (10, 80, "int"),
    "n_z": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_norm, n_z, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    cumret_a = close_a / close_a.shift(n_norm) - 1.0
    cumret_b = close_b / close_b.shift(n_norm) - 1.0

    spread = cumret_a - cumret_b
    spread_mean = spread.rolling(n_z).mean()
    spread_std = spread.rolling(n_z).std()
    z = (spread - spread_mean) / spread_std

    contraction_threshold = spread_std.rolling(4 * n_z).median()
    dispersion_contracted = spread_std < contraction_threshold

    out = pd.DataFrame(
        {
            "cumret_a": cumret_a,
            "cumret_b": cumret_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "contraction_threshold": contraction_threshold,
            "dispersion_contracted": dispersion_contracted,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_norm, n_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_norm, n_z, z_in, z_out, hold_max)

    idx = df_a.index
    n = len(idx)

    z_vals = ind["z"].values
    contracted_vals = ind["dispersion_contracted"].values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue
        ci = bool(contracted_vals[i])

        if position == 0:
            if zi < -z_in and ci:
                position = 1
                entry_bar = i
                entries_long[i] = True
            elif zi > z_in and ci:
                position = -1
                entry_bar = i
                entries_short[i] = True
        elif position == 1:
            bars_held = i - entry_bar
            if zi > -z_out or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            bars_held = i - entry_bar
            if zi < z_out or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                entry_bar = -1

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short