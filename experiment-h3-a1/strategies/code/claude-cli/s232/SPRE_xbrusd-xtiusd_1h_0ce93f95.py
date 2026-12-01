import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "vol_pct": (0.6, 0.95, "float"),
}


def _spread_and_z(df_a, df_b, z_n):
    close_a = df_a["close"]
    close_b = df_b["close"]
    s = np.log(close_a) - np.log(close_b)
    mean_s = s.rolling(window=z_n, min_periods=z_n).mean()
    std_s = s.rolling(window=z_n, min_periods=z_n).std()
    eps = 1e-9
    z = (s - mean_s) / (std_s + eps)
    return s, mean_s, std_s, z


def indicators(df_a, df_b, z_n, z_in, z_out, z_stop, vol_pct):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    s, mean_s, std_s, z = _spread_and_z(df_a, df_b, z_n)

    z_long = max(z_n * 5, z_n + 20)
    std_long = s.rolling(window=z_long, min_periods=z_long).std()

    k_vol = 1.5
    regime_ok = std_s < (k_vol * std_long)

    vol_a_thresh = df_a["volume"].rolling(window=z_n, min_periods=z_n).quantile(vol_pct)
    vol_b_thresh = df_b["volume"].rolling(window=z_n, min_periods=z_n).quantile(vol_pct)
    forced_flow = (df_a["volume"] > vol_a_thresh) | (df_b["volume"] > vol_b_thresh)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["spread_mean"] = mean_s
    out["spread_std"] = std_s
    out["spread_std_long"] = std_long
    out["z"] = z
    out["regime_ok"] = regime_ok
    out["forced_flow"] = forced_flow
    out["vol_a_thresh"] = vol_a_thresh
    out["vol_b_thresh"] = vol_b_thresh
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, z_stop, vol_pct):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, z_stop, vol_pct)
    idx = ind.index

    z = ind["z"]
    regime_ok = ind["regime_ok"].fillna(False)
    forced_flow = ind["forced_flow"].fillna(False)

    valid = z.notna() & ind["spread_std_long"].notna()

    entries_long = valid & regime_ok & forced_flow & (z < -z_in)

    in_long = pd.Series(False, index=idx)
    exit_long = pd.Series(False, index=idx)

    holding = False
    bars_held = 0
    for i in range(len(idx)):
        zt = z.iloc[i]
        if holding:
            bars_held += 1
            if pd.isna(zt):
                should_exit = True
            else:
                should_exit = (zt > -z_out) or (zt < -z_stop) or (bars_held >= 200)
            if should_exit:
                exit_long.iloc[i] = True
                holding = False
                bars_held = 0
        else:
            if entries_long.iloc[i]:
                holding = True
                bars_held = 0
                in_long.iloc[i] = True
            else:
                entries_long.iloc[i] = False

    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    return in_long, exit_long, entries_short, exits_short