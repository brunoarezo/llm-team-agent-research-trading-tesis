import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (30, 220, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def _compute_core(df_a, df_b, z_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    mean = spread.rolling(window=z_len, min_periods=z_len).mean()
    std = spread.rolling(window=z_len, min_periods=z_len).std()

    z = (spread - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, z_len, z_entry, z_exit, max_hold):
    spread, mean, std, z = _compute_core(df_a, df_b, z_len)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["max_hold"] = max_hold

    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, max_hold):
    spread, mean, std, z = _compute_core(df_a, df_b, z_len)

    n = len(z)
    long_entries = pd.Series(False, index=z.index)
    long_exits = pd.Series(False, index=z.index)
    short_entries = pd.Series(False, index=z.index)
    short_exits = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    state = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            bars_in_pos = bars_in_pos + 1 if state != 0 else 0
            continue

        if state == 0:
            if zv < -z_entry:
                state = 1
                bars_in_pos = 0
                long_entries.iat[i] = True
            elif zv > z_entry:
                state = -1
                bars_in_pos = 0
                short_entries.iat[i] = True
        else:
            bars_in_pos += 1
            revert = abs(zv) <= z_exit
            timeout = bars_in_pos >= max_hold

            if state == 1 and (revert or timeout):
                long_exits.iat[i] = True
                state = 0
                bars_in_pos = 0
            elif state == -1 and (revert or timeout):
                short_exits.iat[i] = True
                state = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits