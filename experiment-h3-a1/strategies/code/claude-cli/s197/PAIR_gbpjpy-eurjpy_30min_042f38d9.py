import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_window": (20, 200, "int"),
    "k": (2, 20, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, beta_window, k, z_entry, vol_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    cov_ab = r_a.rolling(beta_window).cov(r_b)
    var_b = r_b.rolling(beta_window).var()
    beta = cov_ab / var_b

    resid = r_a - beta * r_b
    S = resid.rolling(k).sum()

    mean_S = S.rolling(beta_window).mean()
    std_S = S.rolling(beta_window).std()
    z = (S - mean_S) / std_S

    vol_a_avg = df_a["volume"].rolling(beta_window).mean()
    vol_b_avg = df_b["volume"].rolling(beta_window).mean()

    vol_a_spike = (df_a["volume"] > vol_mult * vol_a_avg).fillna(False)
    vol_b_spike = (df_b["volume"] > vol_mult * vol_b_avg).fillna(False)

    dislocation_filter = (vol_a_spike & ~vol_b_spike) | (vol_b_spike & ~vol_a_spike)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["beta"] = beta
    out["resid"] = resid
    out["S"] = S
    out["mean_S"] = mean_S
    out["std_S"] = std_S
    out["z"] = z
    out["vol_a_spike"] = vol_a_spike
    out["vol_b_spike"] = vol_b_spike
    out["dislocation_filter"] = dislocation_filter

    return out


def generate_signals(df_a, df_b, beta_window, k, z_entry, vol_mult, hold_max):
    ind = indicators(df_a, df_b, beta_window, k, z_entry, vol_mult, hold_max)
    z = ind["z"]
    f = ind["dislocation_filter"]

    idx = z.index
    n = len(idx)

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    f_vals = f.to_numpy()

    position = 0
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        fi = bool(f_vals[i])

        if np.isnan(zi):
            continue

        if position == 0:
            if fi and zi < -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_held = 0
            elif fi and zi > z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            exit_now = (abs(zi) < 0.3) or (bars_held >= hold_max)
            if exit_now:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_held = 0

    return long_entries, long_exits, short_entries, short_exits