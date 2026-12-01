import numpy as np
import pandas as pd

PARAM_SPACE = {
    "anchor_len": (300, 1500, "int"),
    "sig_len": (20, 120, "int"),
    "entry_k": (1.2, 3.0, "float"),
    "exit_k": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, anchor_len, sig_len, entry_k, exit_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    min_periods_anchor = max(anchor_len // 2, 2)
    anchor = r.rolling(anchor_len, min_periods=min_periods_anchor).mean()

    d = r - anchor

    min_periods_sig = max(sig_len // 2, 2)
    sigma = d.rolling(sig_len, min_periods=min_periods_sig).std()

    z = d / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["anchor"] = anchor
    out["d"] = d
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, anchor_len, sig_len, entry_k, exit_k, hold_max):
    ind = indicators(df_a, df_b, anchor_len, sig_len, entry_k, exit_k, hold_max)
    d = ind["d"]
    sigma = ind["sigma"]

    valid = d.notna() & sigma.notna() & (sigma > 0)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    d_vals = d.values
    sigma_vals = sigma.values
    valid_vals = valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if position == 1:
                        exits_long.iloc[i] = True
                    else:
                        exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            continue

        di = d_vals[i]
        si = sigma_vals[i]

        if position == 0:
            if di >= entry_k * si:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
            elif di <= -entry_k * si:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_by_reversion = abs(di) <= exit_k * si
            exit_by_time = bars_in_pos >= hold_max
            if exit_by_reversion or exit_by_time:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short