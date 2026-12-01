import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 120, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "k_disp": (0.8, 2.5, "float"),
    "n_disp_ref": (100, 300, "int"),
    "hold_max": (5, 60, "int"),
}


def _spread_and_z(df_a, df_b, n_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(window=n_z, min_periods=n_z).mean()
    std = spread.rolling(window=n_z, min_periods=n_z).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, n_z, k_entry, k_disp, n_disp_ref, hold_max):
    spread, mean, std, z = _spread_and_z(df_a, df_b, n_z)

    # Mediana histórica (solo pasado) de la dispersión reciente del spread,
    # para juzgar si la desviación actual es "grande" en términos absolutos.
    std_median_ref = std.rolling(window=n_disp_ref, min_periods=n_disp_ref).median()
    disp_ratio = std / std_median_ref.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["std_median_ref"] = std_median_ref
    out["disp_ratio"] = disp_ratio
    return out


def generate_signals(df_a, df_b, n_z, k_entry, k_disp, n_disp_ref, hold_max):
    ind = indicators(df_a, df_b, n_z, k_entry, k_disp, n_disp_ref, hold_max)
    z = ind["zscore"]
    disp_ratio = ind["disp_ratio"]

    valid = z.notna() & disp_ratio.notna()

    cheap = valid & (z < -k_entry) & (disp_ratio > k_disp)
    expensive = valid & (z > k_entry) & (disp_ratio > k_disp)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if position == 0:
            if vi and cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            cross_up = vi and (zi >= 0.0)
            timed_out = bars_in_pos >= hold_max
            if cross_up or timed_out:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            cross_down = vi and (zi <= 0.0)
            timed_out = bars_in_pos >= hold_max
            if cross_down or timed_out:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short