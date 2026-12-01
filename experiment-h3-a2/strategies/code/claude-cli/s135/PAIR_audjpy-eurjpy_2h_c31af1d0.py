import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 1.2, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    log_spread = log_a - log_b
    spread_mean = log_spread.rolling(window=n_z, min_periods=n_z).mean()
    spread_std = log_spread.rolling(window=n_z, min_periods=n_z).std()

    zscore = (log_spread - spread_mean) / spread_std

    upper_entry = spread_mean + z_in * spread_std
    lower_entry = spread_mean - z_in * spread_std
    upper_exit = spread_mean + z_out * spread_std
    lower_exit = spread_mean - z_out * spread_std

    hold_max_bars = pd.Series(float(hold_max), index=df_a.index)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "upper_entry": upper_entry,
            "lower_entry": lower_entry,
            "upper_exit": upper_exit,
            "lower_exit": lower_exit,
            "hold_max_bars": hold_max_bars,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max)
    z_vals = ind["zscore"].to_numpy()
    n = len(z_vals)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_in:
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_in:
                entries_short[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            if zi > -z_out or bars_in_pos >= hold_max:
                exits_long[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if zi < z_out or bars_in_pos >= hold_max:
                exits_short[i] = True
                state = 0
                bars_in_pos = 0

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )