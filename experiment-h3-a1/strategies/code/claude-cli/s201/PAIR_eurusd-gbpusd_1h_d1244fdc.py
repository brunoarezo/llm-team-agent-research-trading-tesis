import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (20, 200, "int"),
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    cov_ab = ret_a.rolling(beta_n).cov(ret_b)
    var_b = ret_b.rolling(beta_n).var()
    beta = cov_ab / var_b

    resid = log_a - beta * log_b

    resid_mean = resid.rolling(z_n).mean()
    resid_std = resid.rolling(z_n).std()
    z = (resid - resid_mean) / resid_std

    std_median = resid_std.rolling(500, min_periods=z_n).median()

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["resid"] = resid
    out["resid_mean"] = resid_mean
    out["resid_std"] = resid_std
    out["z"] = z
    out["std_median"] = std_median
    out["noise_ok"] = resid_std > std_median

    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max)
    z = ind["z"]
    noise_ok = ind["noise_ok"].fillna(False)
    valid = z.notna()

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    noise_vals = noise_ok.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if noise_vals[i] and zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif noise_vals[i] and zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short