import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta_win": (20, 200, "int"),
    "z_win": (40, 240, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    cov_ab = log_a.rolling(beta_win).cov(log_b)
    var_b = log_b.rolling(beta_win).var()
    var_b = var_b.replace(0.0, np.nan)
    beta = cov_ab / var_b

    spread = log_a - beta * log_b
    spread_mean = spread.rolling(z_win).mean()
    spread_std = spread.rolling(z_win).std()
    spread_std = spread_std.replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(
        {
            "beta": beta,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    n = len(z)
    long_entries = pd.Series(False, index=z.index)
    long_exits = pd.Series(False, index=z.index)
    short_entries = pd.Series(False, index=z.index)
    short_exits = pd.Series(False, index=z.index)

    position = 0
    bars_in_pos = 0

    z_values = z.to_numpy()
    for i in range(n):
        zi = z_values[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            timed_out = bars_in_pos >= hold_max
            reverted = abs(zi) < z_exit

            if position == 1 and (reverted or timed_out):
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (reverted or timed_out):
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    full_index = df_a.index
    long_entries = long_entries.reindex(full_index, fill_value=False)
    long_exits = long_exits.reindex(full_index, fill_value=False)
    short_entries = short_entries.reindex(full_index, fill_value=False)
    short_exits = short_exits.reindex(full_index, fill_value=False)

    return long_entries, long_exits, short_entries, short_exits