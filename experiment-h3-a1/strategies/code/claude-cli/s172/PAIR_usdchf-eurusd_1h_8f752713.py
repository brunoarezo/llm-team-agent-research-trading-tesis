import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (6, 96, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a + log_b
    spread_mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    spread_std_safe = spread_std.replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(z)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_values = z.values

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        zt = z_values[i]
        if np.isnan(zt):
            continue

        if state == 0:
            if zt <= -z_entry:
                entries_long.iloc[i] = True
                state = 1
                bars_held = 0
            elif zt >= z_entry:
                entries_short.iloc[i] = True
                state = -1
                bars_held = 0

        elif state == 1:
            bars_held += 1
            if zt >= -z_exit or bars_held >= hold_max:
                exits_long.iloc[i] = True
                state = 0
                bars_held = 0

        elif state == -1:
            bars_held += 1
            if zt <= z_exit or bars_held >= hold_max:
                exits_short.iloc[i] = True
                state = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short