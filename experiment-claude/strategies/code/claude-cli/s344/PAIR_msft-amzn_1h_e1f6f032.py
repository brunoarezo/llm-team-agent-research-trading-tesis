import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "vol_floor": (5.0, 60.0, "float"),
}


def _compute_core(df_a, df_b, z_n):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    std = log_ratio.rolling(window=z_n, min_periods=z_n).std()

    z = (log_ratio - mean) / std.replace(0, np.nan)

    vol_rank = std.rolling(window=500, min_periods=z_n).apply(
        lambda w: (w <= w[-1]).mean() * 100.0, raw=True
    )

    return common_idx, log_ratio, mean, std, z, vol_rank


def indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max, vol_floor):
    common_idx, log_ratio, mean, std, z, vol_rank = _compute_core(df_a, df_b, z_n)

    out = pd.DataFrame(index=common_idx)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["vol_percentile"] = vol_rank
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, hold_max, vol_floor):
    common_idx, log_ratio, mean, std, z, vol_rank = _compute_core(df_a, df_b, z_n)

    n = len(common_idx)
    entradas_largo = pd.Series(False, index=common_idx)
    salidas_largo = pd.Series(False, index=common_idx)
    entradas_corto = pd.Series(False, index=common_idx)
    salidas_corto = pd.Series(False, index=common_idx)

    z_vals = z.values
    vol_vals = vol_rank.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]

        if np.isnan(zi) or np.isnan(voli):
            continue

        vol_ok = voli >= vol_floor

        if position == 0:
            if vol_ok and zi <= -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok and zi >= z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto