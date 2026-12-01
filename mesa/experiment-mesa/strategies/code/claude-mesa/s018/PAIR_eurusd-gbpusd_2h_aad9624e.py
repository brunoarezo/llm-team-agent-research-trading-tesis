import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w_z": (20, 150, "int"),
    "k_sig": (0.8, 2.2, "float"),
    "theta": (0.5, 0.95, "float"),
}


def _spread_z(df_a, df_b, w_z):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    mu = s.rolling(w_z, min_periods=w_z).mean()
    sd = s.rolling(w_z, min_periods=w_z).std()
    z = (s - mu) / sd
    return s, mu, sd, z


def indicators(df_a, df_b, w_z, k_sig, theta):
    s, mu, sd, z = _spread_z(df_a, df_b, w_z)

    r6_a = np.log(df_a["close"] / df_a["close"].shift(6))
    r6_b = np.log(df_b["close"] / df_b["close"].shift(6))
    same_sign = (np.sign(r6_a) == np.sign(r6_b)) & (r6_a != 0) & (r6_b != 0)

    is_midnight = df_a.index.hour == 0

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mu"] = mu
    out["sd"] = sd
    out["z"] = z
    out["r6_a"] = r6_a
    out["r6_b"] = r6_b
    out["same_sign"] = same_sign
    out["is_midnight"] = is_midnight
    return out


def generate_signals(df_a, df_b, w_z, k_sig, theta):
    ind = indicators(df_a, df_b, w_z, k_sig, theta)
    s = ind["s"]
    z = ind["z"]
    mu = ind["mu"]
    sd = ind["sd"]
    same_sign = ind["same_sign"]
    is_midnight = ind["is_midnight"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna() & mu.notna() & sd.notna() & (sd > 0) & same_sign.notna()

    position = 0  # 0 none, 1 long spread, -1 short spread
    z_E = sd_E = mu_E = 0.0
    entry_i = -1

    z_vals = z.values
    s_vals = s.values
    mu_vals = mu.values
    sd_vals = sd.values
    same_sign_vals = same_sign.values
    valid_vals = valid.values
    midnight_vals = is_midnight.values

    for i in range(n):
        if position == 0:
            if not valid_vals[i] or midnight_vals[i]:
                continue
            if z_vals[i] <= -k_sig and same_sign_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                z_E = z_vals[i]
                sd_E = sd_vals[i]
                mu_E = mu_vals[i]
                entry_i = i
            elif z_vals[i] >= k_sig and same_sign_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                z_E = z_vals[i]
                sd_E = sd_vals[i]
                mu_E = mu_vals[i]
                entry_i = i
        else:
            if not valid_vals[i]:
                continue
            dev = s_vals[i] - mu_E
            abs_zE = abs(z_E)

            cond_revert = abs(dev) <= (1 - theta) * abs_zE * sd_E
            if position == 1:
                cond_adverse = dev <= -(abs_zE + 1.5) * sd_E
            else:
                cond_adverse = dev >= (abs_zE + 1.5) * sd_E
            cond_timeout = (i - entry_i) >= 60

            if cond_revert or cond_adverse or cond_timeout:
                if midnight_vals[i]:
                    continue
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                entry_i = -1

    return entries_long, exits_long, entries_short, exits_short