import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ret_len": (5, 60, "int"),
    "z_len": (20, 150, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore(df_a, df_b, ret_len, z_len):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(ret_len)
    ret_b = log_b - log_b.shift(ret_len)

    rel_ret = ret_a - ret_b

    mean = rel_ret.rolling(z_len).mean()
    std = rel_ret.rolling(z_len).std()

    z = (rel_ret - mean) / std.replace(0, np.nan)
    return rel_ret, mean, std, z


def indicators(df_a, df_b, ret_len, z_len, z_in, z_out, hold_max):
    rel_ret, mean, std, z = _zscore(df_a, df_b, ret_len, z_len)

    out = pd.DataFrame(index=df_a.index)
    out["log_price_a"] = np.log(df_a["close"])
    out["log_price_b"] = np.log(df_b["close"])
    out["rel_ret"] = rel_ret
    out["rel_ret_mean"] = mean
    out["rel_ret_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ret_len, z_len, z_in, z_out, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ret_len, z_len)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            if valid and zi <= -z_in:
                entries_long.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and zi >= z_in:
                entries_short.iat[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (valid and abs(zi) <= z_out) or bars_in_pos >= hold_max:
                exits_long.iat[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (valid and abs(zi) <= z_out) or bars_in_pos >= hold_max:
                exits_short.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short