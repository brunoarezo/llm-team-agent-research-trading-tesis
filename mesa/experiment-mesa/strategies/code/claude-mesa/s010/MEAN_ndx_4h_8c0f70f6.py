import pandas as pd
import numpy as np

PARAM_SPACE = {
    "W_a": (10, 80, "int"),
    "W_s": (40, 300, "int"),
    "z_in": (1.0, 3.5, "float"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, W_a, W_s, z_in, hold_max):
    close = df["close"]

    med_t = close.rolling(window=W_a, min_periods=W_a).median()

    ret = close.pct_change()
    q75 = ret.rolling(window=W_s, min_periods=W_s).quantile(0.75)
    q25 = ret.rolling(window=W_s, min_periods=W_s).quantile(0.25)
    iqr_ret = q75 - q25
    s_t = iqr_ret / 1.349

    resid_rel = (close - med_t) / med_t
    z_t = resid_rel / s_t.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["med_t"] = med_t
    out["s_t"] = s_t
    out["z_t"] = z_t
    return out


def generate_signals(df, W_a, W_s, z_in, hold_max):
    close = df["close"]
    ind = indicators(df, W_a, W_s, z_in, hold_max)
    z_t = ind["z_t"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    entry_price = None

    z_vals = z_t.values
    close_vals = close.values

    for i in range(n):
        if not in_position:
            if np.isfinite(z_vals[i]) and z_vals[i] <= -z_in:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                continue
        else:
            bars_held = i - entry_idx
            cond_revert = np.isfinite(z_vals[i]) and z_vals[i] >= -0.25
            cond_time = bars_held >= hold_max
            cond_stop = close_vals[i] < 0.96 * entry_price

            if cond_revert or cond_time or cond_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_price = None

    return entries, exits