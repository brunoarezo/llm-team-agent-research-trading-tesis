import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "vol_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_z(df_a, df_b, z_n, vol_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    spread_mean = spread.rolling(z_n).mean()
    spread_std = spread.rolling(z_n).std()

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    z_std = z.rolling(vol_n).std()
    z_std_median = z_std.rolling(vol_n).median()

    return spread, spread_mean, spread_std, z, z_std, z_std_median


def indicators(df_a, df_b, z_n, vol_n, z_entry, z_exit, hold_max):
    spread, spread_mean, spread_std, z, z_std, z_std_median = _spread_z(
        df_a, df_b, z_n, vol_n
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = z
    out["zscore_vol"] = z_std
    out["zscore_vol_median"] = z_std_median
    out["ampl_ok"] = z_std > z_std_median
    return out


def generate_signals(df_a, df_b, z_n, vol_n, z_entry, z_exit, hold_max):
    spread, spread_mean, spread_std, z, z_std, z_std_median = _spread_z(
        df_a, df_b, z_n, vol_n
    )

    ampl_ok = z_std > z_std_median
    valid = z.notna() & z_std.notna() & z_std_median.notna()

    cheap = (z < -z_entry) & ampl_ok & valid
    expensive = (z > z_entry) & ampl_ok & valid

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not math.isnan(zi) if zi is not None else False

        if position == 0:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            revert = zi_valid and (abs(zi) < z_exit)
            timeout = bars_in_pos >= hold_max
            if revert or timeout:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            revert = zi_valid and (abs(zi) < z_exit)
            timeout = bars_in_pos >= hold_max
            if revert or timeout:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short