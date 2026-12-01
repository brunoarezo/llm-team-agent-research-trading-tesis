import pandas as pd
import numpy as np

PARAM_SPACE = {
    "base_len": (20, 300, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 0.75, "float"),
    "min_bps": (5, 30, "float"),
    "max_bars": (3, 25, "int"),
}


def _compute_base(df_a, df_b, base_len):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    base = log_a - log_b

    m = base.rolling(window=base_len, min_periods=base_len).mean()
    s = base.rolling(window=base_len, min_periods=base_len).std(ddof=0)

    z = (base - m) / s.replace(0.0, np.nan)
    d_bps = (base - m).abs() * 10000.0

    return common_idx, base, m, s, z, d_bps


def indicators(df_a, df_b, base_len, z_in, z_out, min_bps, max_bars):
    common_idx, base, m, s, z, d_bps = _compute_base(df_a, df_b, base_len)

    out = pd.DataFrame(index=common_idx)
    out["base"] = base
    out["base_mean"] = m
    out["base_std"] = s
    out["z"] = z
    out["div_bps"] = d_bps
    return out


def generate_signals(df_a, df_b, base_len, z_in, z_out, min_bps, max_bars):
    common_idx, base, m, s, z, d_bps = _compute_base(df_a, df_b, base_len)
    stop_z = max(z_in * 2.0, z_in + 2.0)

    n = len(common_idx)
    entries_long = pd.Series(False, index=common_idx)
    exits_long = pd.Series(False, index=common_idx)
    entries_short = pd.Series(False, index=common_idx)
    exits_short = pd.Series(False, index=common_idx)

    z_vals = z.values
    d_vals = d_bps.values

    position = 0  # 0 = sin posición, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zt = z_vals[i]
        dt = d_vals[i]

        if np.isnan(zt) or np.isnan(dt):
            continue

        if position == 0:
            if zt < -z_in and dt > min_bps:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zt > z_in and dt > min_bps:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zt) < z_out or bars_in_pos >= max_bars or zt < -stop_z:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zt) < z_out or bars_in_pos >= max_bars or zt > stop_z:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short