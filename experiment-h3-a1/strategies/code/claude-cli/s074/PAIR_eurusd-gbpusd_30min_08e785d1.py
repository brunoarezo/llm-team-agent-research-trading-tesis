import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta_win": (20, 200, "int"),
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (20, 300, "int"),
}


def _rolling_beta(y, x, window):
    # Beta rodante de una regresión y = beta*x, vía momentos móviles.
    x_mean = x.rolling(window).mean()
    y_mean = y.rolling(window).mean()
    xy_mean = (x * y).rolling(window).mean()
    xx_mean = (x * x).rolling(window).mean()
    cov = xy_mean - x_mean * y_mean
    var = xx_mean - x_mean * x_mean
    beta = cov / var.replace(0.0, np.nan)
    return beta


def _residual_zscore(df_a, df_b, beta_win, z_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    beta = _rolling_beta(log_a, log_b, beta_win)
    residual = log_a - beta * log_b

    r_mean = residual.rolling(z_win).mean()
    r_std = residual.rolling(z_win).std()
    zscore = (residual - r_mean) / r_std.replace(0.0, np.nan)

    return beta, residual, r_mean, r_std, zscore


def indicators(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    beta, residual, r_mean, r_std, zscore = _residual_zscore(
        df_a, df_b, beta_win, z_win
    )

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["residual"] = residual
    out["residual_mean"] = r_mean
    out["residual_std"] = r_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max)
    z = ind["zscore"].to_numpy()
    n = len(z)

    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_entry:
                long_entries[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_entry:
                short_entries[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            reverted = abs(zi) < z_exit
            timed_out = bars_in_pos >= hold_max
            if state == 1 and (reverted or timed_out):
                long_exits[i] = True
                state = 0
                bars_in_pos = 0
            elif state == -1 and (reverted or timed_out):
                short_exits[i] = True
                state = 0
                bars_in_pos = 0

    idx = df_a.index
    return (
        pd.Series(long_entries, index=idx),
        pd.Series(long_exits, index=idx),
        pd.Series(short_entries, index=idx),
        pd.Series(short_exits, index=idx),
    )