import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 60, "int"),
    "z_len": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
}


def _build_spread(df_a, df_b, vol_len, z_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()

    vol_a = ret_a.rolling(vol_len).std()
    vol_b = ret_b.rolling(vol_len).std()

    norm_a = ret_a / vol_a
    norm_b = ret_b / vol_b

    norm_a = norm_a.replace([np.inf, -np.inf], np.nan)
    norm_b = norm_b.replace([np.inf, -np.inf], np.nan)

    cum_a = norm_a.cumsum()
    cum_b = norm_b.cumsum()

    spread = cum_a - cum_b

    spread_mean = spread.rolling(z_len).mean()
    spread_std = spread.rolling(z_len).std()

    z = (spread - spread_mean) / spread_std
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, spread_mean, spread_std, z


def indicators(df_a, df_b, vol_len, z_len, z_entry, z_exit, z_stop):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread, spread_mean, spread_std, z = _build_spread(df_a, df_b, vol_len, z_len)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = z
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["z_stop"] = z_stop
    return out


def generate_signals(df_a, df_b, vol_len, z_len, z_entry, z_exit, z_stop):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread, spread_mean, spread_std, z = _build_spread(df_a, df_b, vol_len, z_len)

    valid = z.notna()

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    in_long = False
    in_short = False
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(len(idx)):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if in_long:
            bars_in_pos += 1
            exit_cond = (zi > -z_exit) or (abs(zi) > z_stop) or (bars_in_pos >= 1_000_000)
            if exit_cond:
                long_exits.iloc[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            exit_cond = (zi < z_exit) or (abs(zi) > z_stop) or (bars_in_pos >= 1_000_000)
            if exit_cond:
                short_exits.iloc[i] = True
                in_short = False
                bars_in_pos = 0
        else:
            if zi < -z_entry and abs(zi) <= z_stop:
                long_entries.iloc[i] = True
                in_long = True
                bars_in_pos = 0
            elif zi > z_entry and abs(zi) <= z_stop:
                short_entries.iloc[i] = True
                in_short = True
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits