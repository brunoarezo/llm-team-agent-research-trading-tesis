import pandas as pd
import numpy as np

PARAM_SPACE = {
    "imp_n": (2, 12, "int"),
    "vol_n": (20, 150, "int"),
    "k_entry": (1.0, 3.5, "float"),
    "hold_max": (4, 60, "int"),
}


def indicators(df_a, df_b, imp_n, vol_n, k_entry, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_ag = log_a.diff(imp_n)
    r_au = log_b.diff(imp_n)

    sd_ag = r_ag.rolling(vol_n).std()
    sd_au = r_au.rolling(vol_n).std()

    beta_t = sd_ag / sd_au.replace(0.0, np.nan)

    d_t = r_ag - beta_t * r_au

    sd_d = d_t.rolling(vol_n).std()
    k_t = d_t / sd_d.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["beta_t"] = beta_t
    out["d_t"] = d_t
    out["sd_d"] = sd_d
    out["k_t"] = k_t
    return out


def generate_signals(df_a, df_b, imp_n, vol_n, k_entry, hold_max):
    ind = indicators(df_a, df_b, imp_n, vol_n, k_entry, hold_max)
    k_t = ind["k_t"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    k_vals = k_t.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    prev_k = np.nan

    for i in range(n):
        k_now = k_vals[i]

        if np.isnan(k_now):
            prev_k = k_now
            continue

        if position == 0:
            if k_now < -k_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif k_now > k_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            cross_up = (not np.isnan(prev_k)) and (prev_k < 0.0) and (k_now >= 0.0)
            if cross_up or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            cross_down = (not np.isnan(prev_k)) and (prev_k > 0.0) and (k_now <= 0.0)
            if cross_down or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

        prev_k = k_now

    return entries_long, exits_long, entries_short, exits_short