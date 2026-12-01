import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_win": (10, 60, "int"),
    "max_hold": (10, 100, "int"),
}


def _spread_and_stats(df_a, df_b, z_win, vol_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a + log_b

    mean = s.rolling(z_win, min_periods=z_win).mean()
    std = s.rolling(z_win, min_periods=z_win).std()
    z = (s - mean) / std.replace(0.0, np.nan)

    ret = s.diff()
    realized_vol = ret.rolling(vol_win, min_periods=vol_win).std()
    vol_median = realized_vol.rolling(vol_win * 5, min_periods=vol_win * 5).median()

    return s, mean, std, z, realized_vol, vol_median


def indicators(df_a, df_b, z_win, z_in, z_out, vol_win, max_hold):
    s, mean, std, z, realized_vol, vol_median = _spread_and_stats(df_a, df_b, z_win, vol_win)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["regime_ok"] = realized_vol <= vol_median
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, vol_win, max_hold):
    s, mean, std, z, realized_vol, vol_median = _spread_and_stats(df_a, df_b, z_win, vol_win)

    regime_ok = realized_vol <= vol_median
    valid = z.notna() & regime_ok.notna()

    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values
    ok_vals = regime_ok.values
    valid_vals = valid.values
    n = len(df_a)

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        oki = ok_vals[i]

        if position == 0:
            if zi <= -z_in and oki:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_in and oki:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short