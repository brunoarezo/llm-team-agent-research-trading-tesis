import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["zscore"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.values
    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zt = z_vals[i]
        if np.isnan(zt):
            continue

        if state == 0:
            if zt <= -entry_z:
                entries_long.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zt >= entry_z:
                entries_short.iloc[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            if abs(zt) <= exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if abs(zt) <= exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short