import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (30, 150, "int"),
    "z_n": (30, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov_ab = log_a.rolling(beta_n).cov(log_b)
    var_b = log_b.rolling(beta_n).var()
    beta = cov_ab / var_b

    alpha = log_a.rolling(beta_n).mean() - beta * log_b.rolling(beta_n).mean()

    resid = log_a - (alpha + beta * log_b)

    resid_mean = resid.rolling(z_n).mean()
    resid_std = resid.rolling(z_n).std()
    z = (resid - resid_mean) / resid_std

    disp = resid.rolling(z_n).std()
    disp_median = disp.rolling(beta_n).median()
    wide_dispersion = disp > disp_median

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["alpha"] = alpha
    out["resid"] = resid
    out["resid_mean"] = resid_mean
    out["resid_std"] = resid_std
    out["z"] = z
    out["disp"] = disp
    out["disp_median"] = disp_median
    out["wide_dispersion"] = wide_dispersion
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max)
    z = ind["z"]
    wide = ind["wide_dispersion"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    wide_vals = wide.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        wi = wide_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if wi and zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif wi and zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or zi > z_in or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or zi < -z_in or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short