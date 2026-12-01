import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 20, "int"),
    "n": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "max_bars": (5, 60, "int"),
}


def indicators(df_a, df_b, k, n, entry_z, max_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b
    d = r - r.shift(k)
    std_d = d.rolling(n).std()
    z = d / std_d

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["delta"] = d
    out["std_delta"] = std_d
    out["z"] = z
    return out


def generate_signals(df_a, df_b, k, n, entry_z, max_bars):
    ind = indicators(df_a, df_b, k, n, entry_z, max_bars)
    z = ind["z"]

    idx = z.index
    n_bars = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev = np.roll(z_vals, 1)
    z_prev[0] = np.nan

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n_bars):
        zi = z_vals[i]
        zp = z_prev[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            crossed_zero = False
            if not np.isnan(zp):
                if position == 1 and (zp < 0) and (zi >= 0):
                    crossed_zero = True
                elif position == -1 and (zp > 0) and (zi <= 0):
                    crossed_zero = True

            timed_out = bars_in_pos >= max_bars

            if crossed_zero or timed_out:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short