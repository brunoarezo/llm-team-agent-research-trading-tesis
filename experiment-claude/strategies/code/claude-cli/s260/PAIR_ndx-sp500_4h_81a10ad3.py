import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "n_amp": (20, 200, "int"),
    "amp_mult": (0.7, 1.4, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, n_z, z_in, n_amp, amp_mult, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    residual = log_a - log_b
    mean_res = residual.rolling(n_z, min_periods=n_z).mean()
    std_res = residual.rolling(n_z, min_periods=n_z).std()
    zscore = (residual - mean_res) / std_res

    amp_median = std_res.rolling(n_amp, min_periods=n_amp).median()
    amp_threshold = amp_median * amp_mult
    amp_filter = std_res > amp_threshold

    out = pd.DataFrame(
        {
            "residual": residual,
            "mean_res": mean_res,
            "std_res": std_res,
            "zscore": zscore,
            "amp_median": amp_median,
            "amp_threshold": amp_threshold,
            "amp_filter": amp_filter.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_in, n_amp, amp_mult, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, n_amp, amp_mult, hold_max)

    z = ind["zscore"].values
    amp = ind["amp_filter"].values

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        ai = amp[i]

        if np.isnan(zi) or np.isnan(ai):
            continue

        if position == 0:
            if zi < -z_in and ai > 0.5:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in and ai > 0.5:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= 0.0 or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= 0.0 or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short