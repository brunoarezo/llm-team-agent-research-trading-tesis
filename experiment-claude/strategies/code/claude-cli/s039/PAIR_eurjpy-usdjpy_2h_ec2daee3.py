import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (15, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_ratio_min": (0.6, 1.8, "float"),
    "hold_bars": (5, 60, "int"),
}


def _spread_stats(df_a, df_b, n_z):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)

    mean_n = spread.rolling(window=n_z, min_periods=n_z).mean()
    std_n = spread.rolling(window=n_z, min_periods=n_z).std()

    n_far = 4 * n_z
    std_far = spread.rolling(window=n_far, min_periods=n_far).std()

    zscore = (spread - mean_n) / std_n.replace(0.0, np.nan)
    vol_ratio = std_n / std_far.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean_n": mean_n,
            "std_n": std_n,
            "std_far": std_far,
            "zscore": zscore,
            "vol_ratio": vol_ratio,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, n_z, z_in, z_out, vol_ratio_min, hold_bars):
    return _spread_stats(df_a, df_b, n_z)


def generate_signals(df_a, df_b, n_z, z_in, z_out, vol_ratio_min, hold_bars):
    stats = _spread_stats(df_a, df_b, n_z)
    idx = stats.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = stats["zscore"]
    vr_vals = stats["vol_ratio"]

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for t in idx:
        z = z_vals.loc[t]
        vr = vr_vals.loc[t]

        if pd.isna(z) or pd.isna(vr):
            continue

        if position == 0:
            if z < -z_in and vr > vol_ratio_min:
                entries_long.loc[t] = True
                position = 1
                bars_in_pos = 0
            elif z > z_in and vr > vol_ratio_min:
                entries_short.loc[t] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(z) < z_out or bars_in_pos >= hold_bars:
                exits_long.loc[t] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(z) < z_out or bars_in_pos >= hold_bars:
                exits_short.loc[t] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short