import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lb_len": (20, 160, "int"),
    "z_thr": (1.2, 3.5, "float"),
}


def _weighted_spread(df_a, df_b, lb_len):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    sd_a = ret_a.rolling(window=lb_len, min_periods=lb_len).std()
    sd_b = ret_b.rolling(window=lb_len, min_periods=lb_len).std()

    denom = sd_a + sd_b
    w_a = sd_b / denom
    w_b = sd_a / denom

    spread = w_a * log_a - w_b * log_b

    mu = spread.rolling(window=lb_len, min_periods=lb_len).mean()
    sd = spread.rolling(window=lb_len, min_periods=lb_len).std()

    z = (spread - mu) / sd

    return spread, mu, sd, z, w_a, w_b


def indicators(df_a, df_b, lb_len, z_thr):
    spread, mu, sd, z, w_a, w_b = _weighted_spread(df_a, df_b, lb_len)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mu"] = mu
    out["sd"] = sd
    out["z"] = z
    out["w_a"] = w_a
    out["w_b"] = w_b
    out["z_thr"] = z_thr
    return out


def generate_signals(df_a, df_b, lb_len, z_thr):
    _, _, _, z, _, _ = _weighted_spread(df_a, df_b, lb_len)

    z_exit_normal = 0.5
    z_exit_extreme = 4.0

    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_thr:
                entries_long.iloc[i] = True
                position = 1
            elif zi >= z_thr:
                entries_short.iloc[i] = True
                position = -1
        elif position == 1:
            if abs(zi) <= z_exit_normal or zi <= -z_exit_extreme:
                exits_long.iloc[i] = True
                position = 0
        elif position == -1:
            if abs(zi) <= z_exit_normal or zi >= z_exit_extreme:
                exits_short.iloc[i] = True
                position = 0

    return entries_long, exits_long, entries_short, exits_short