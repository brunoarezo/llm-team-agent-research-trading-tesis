import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (10, 100, "int"),
    "vol_window": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_z(df_a, df_b, z_window, vol_window):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    d = s.diff()

    mean_s = s.rolling(window=z_window, min_periods=z_window).mean()
    std_d = d.rolling(window=vol_window, min_periods=vol_window).std()

    denom = std_d * np.sqrt(z_window)
    z = (s - mean_s) / denom.replace(0.0, np.nan)

    return s, d, mean_s, std_d, z


def indicators(df_a, df_b, z_window, vol_window, z_entry, z_exit, hold_max):
    s, d, mean_s, std_d, z = _compute_z(df_a, df_b, z_window, vol_window)

    z_shifted = z.shift(1)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["spread_diff"] = d
    out["spread_mean"] = mean_s
    out["diff_std"] = std_d
    out["zscore"] = z
    out["zscore_prev"] = z_shifted
    return out


def generate_signals(df_a, df_b, z_window, vol_window, z_entry, z_exit, hold_max):
    s, d, mean_s, std_d, z = _compute_z(df_a, df_b, z_window, vol_window)

    # Usar solo información ya cerrada: desplazar el z-score una barra.
    z_shifted = z.shift(1)

    entries_long = z_shifted < -z_entry
    entries_short = z_shifted > z_entry
    exit_condition = z_shifted.abs() < z_exit

    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exit_condition = exit_condition.fillna(False)

    index = z_shifted.index
    exits_long = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    final_entries_long = pd.Series(False, index=index)
    final_entries_short = pd.Series(False, index=index)

    for i in range(len(index)):
        idx = index[i]
        e_long = bool(entries_long.iloc[i])
        e_short = bool(entries_short.iloc[i])
        exit_sig = bool(exit_condition.iloc[i])

        if in_long:
            bars_in_pos += 1
            if exit_sig or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if exit_sig or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if e_long and not e_short:
                final_entries_long.iloc[i] = True
                in_long = True
                bars_in_pos = 0
            elif e_short and not e_long:
                final_entries_short.iloc[i] = True
                in_short = True
                bars_in_pos = 0

    return final_entries_long, exits_long, final_entries_short, exits_short