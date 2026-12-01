import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "spread_n": (10, 80, "int"),
    "entry_k": (0.8, 3.0, "float"),
    "vol_cap_q": (0.70, 0.95, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, vol_n, spread_n, entry_k, vol_cap_q, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    std_a = ret_a.rolling(vol_n).std()
    std_b = ret_b.rolling(vol_n).std()

    z_a = ret_a / std_a
    z_b = ret_b / std_b

    diff = z_b - z_a
    spread = diff.rolling(spread_n).sum()

    vol_hist_n = 250
    vol_rank = std_a.rolling(vol_hist_n).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else np.nan, raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["std_a"] = std_a
    out["std_b"] = std_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["vol_a_rank"] = vol_rank
    out["vol_cap_q"] = vol_cap_q
    out["entry_k"] = entry_k
    return out


def generate_signals(df_a, df_b, vol_n, spread_n, entry_k, vol_cap_q, hold_max):
    ind = indicators(df_a, df_b, vol_n, spread_n, entry_k, vol_cap_q, hold_max)
    spread = ind["spread"]
    vol_rank = ind["vol_a_rank"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = spread.notna() & vol_rank.notna()
    calm = vol_rank < vol_cap_q
    extreme = vol_rank >= 0.90

    spread_vals = spread.values
    calm_vals = calm.values
    extreme_vals = extreme.values
    valid_vals = valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                # datos insuficientes: mantenemos posicion sin generar señal nueva
                bars_in_pos += 1
            continue

        s = spread_vals[i]

        if position == 0:
            if calm_vals[i]:
                if s < -entry_k:
                    entries_long[idx[i]] = True
                    position = 1
                    bars_in_pos = 0
                elif s > entry_k:
                    entries_short[idx[i]] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if extreme_vals[i] or s >= 0 or bars_in_pos >= hold_max:
                exits_long[idx[i]] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if extreme_vals[i] or s <= 0 or bars_in_pos >= hold_max:
                exits_short[idx[i]] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short