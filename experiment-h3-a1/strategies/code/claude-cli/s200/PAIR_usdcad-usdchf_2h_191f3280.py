import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta_n": (20, 200, "int"),
    "z_n": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _rolling_beta(log_a, log_b, beta_n):
    # Beta rodante de OLS de log_a sobre log_b (con intercepto implícito vía centrado),
    # usando solo información hasta la barra actual (ventanas cerradas).
    mean_a = log_a.rolling(beta_n).mean()
    mean_b = log_b.rolling(beta_n).mean()
    cov = (log_a * log_b).rolling(beta_n).mean() - mean_a * mean_b
    var_b = (log_b * log_b).rolling(beta_n).mean() - mean_b * mean_b
    beta = cov / var_b.replace(0.0, np.nan)
    return beta


def indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    # df_a = usdcad, df_b = usdchf
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    idx = df_a.index.union(df_b.index)
    log_a = log_a.reindex(idx).ffill()
    log_b = log_b.reindex(idx).ffill()

    beta = _rolling_beta(log_a, log_b, beta_n)

    residual = log_a - beta * log_b

    resid_mean = residual.rolling(z_n).mean()
    resid_std = residual.rolling(z_n).std()

    zscore = (residual - resid_mean) / resid_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["residual"] = residual
    out["resid_mean"] = resid_mean
    out["resid_std"] = resid_std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short