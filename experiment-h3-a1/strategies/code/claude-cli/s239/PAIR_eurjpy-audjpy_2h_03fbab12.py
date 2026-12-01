import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_norm": (20, 200, "int"),
    "n_z": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _spread_z(df_a, df_b, n_norm, n_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(n_norm)
    ret_b = log_b - log_b.shift(n_norm)

    spread = ret_a - ret_b

    mean = spread.rolling(window=n_z).mean()
    std = spread.rolling(window=n_z).std()

    z = (spread - mean) / std.replace(0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, n_norm, n_z, z_in, z_out, hold_max):
    spread, mean, std, z = _spread_z(df_a, df_b, n_norm, n_z)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(n_norm)
    out["ret_b"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(n_norm)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z

    return out


def generate_signals(df_a, df_b, n_norm, n_z, z_in, z_out, hold_max):
    spread, mean, std, z = _spread_z(df_a, df_b, n_norm, n_z)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = False

            if position == 1 and zi > -z_out:
                should_exit = True
            elif position == -1 and zi < z_out:
                should_exit = True

            if bars_in_pos >= hold_max:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short