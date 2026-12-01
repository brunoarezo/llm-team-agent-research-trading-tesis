import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 120, "int"),
    "ventana_vol": (10, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "barras_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, ventana_vol, umbral_z, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a).diff()
    log_ret_b = np.log(close_b).diff()

    vol_a = log_ret_a.rolling(ventana_vol, min_periods=ventana_vol).std()
    vol_b = log_ret_b.rolling(ventana_vol, min_periods=ventana_vol).std()

    norm_ret_a = log_ret_a / vol_a.replace(0, np.nan)
    norm_ret_b = log_ret_b / vol_b.replace(0, np.nan)

    cum_a = norm_ret_a.rolling(ventana, min_periods=ventana).sum()
    cum_b = norm_ret_b.rolling(ventana, min_periods=ventana).sum()

    cum_diff = cum_a - cum_b

    disp = cum_diff.rolling(ventana_vol, min_periods=ventana_vol).std()
    zscore = cum_diff / disp.replace(0, np.nan)

    out = pd.DataFrame(index=close_a.index)
    out["log_ret_a"] = log_ret_a
    out["log_ret_b"] = log_ret_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["norm_ret_a"] = norm_ret_a
    out["norm_ret_b"] = norm_ret_b
    out["cum_a"] = cum_a
    out["cum_b"] = cum_b
    out["cum_diff"] = cum_diff
    out["disp"] = disp
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, ventana_vol, umbral_z, barras_max):
    ind = indicators(df_a, df_b, ventana, ventana_vol, umbral_z, barras_max)
    cum_diff = ind["cum_diff"]
    zscore = ind["zscore"]

    entry_long_raw = (cum_diff > 0) & (zscore > umbral_z)
    entry_short_raw = (cum_diff < 0) & (zscore < -umbral_z)

    idx = cum_diff.index
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0
    entry_bar = -1

    cum_diff_vals = cum_diff.to_numpy()
    entry_long_vals = entry_long_raw.to_numpy()
    entry_short_vals = entry_short_raw.to_numpy()

    for i in range(len(idx)):
        diff_t = cum_diff_vals[i]
        if np.isnan(diff_t):
            continue

        if position == 0:
            if entry_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                entry_bar = i
            elif entry_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                entry_bar = i
        elif position == 1:
            crossed = diff_t <= 0
            timed_out = (i - entry_bar) >= barras_max
            if crossed or timed_out:
                exits_long.iloc[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            crossed = diff_t >= 0
            timed_out = (i - entry_bar) >= barras_max
            if crossed or timed_out:
                exits_short.iloc[i] = True
                position = 0
                entry_bar = -1

    return entries_long, exits_long, entries_short, exits_short