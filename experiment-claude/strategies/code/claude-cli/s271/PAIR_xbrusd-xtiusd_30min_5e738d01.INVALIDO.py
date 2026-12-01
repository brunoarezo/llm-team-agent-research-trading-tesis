import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "min_gap": (0.5, 5.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lookback, z_in, z_out, min_gap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(close_a.index)

    b = close_a - close_b
    m = b.rolling(window=lookback, min_periods=lookback).mean()
    s = b.rolling(window=lookback, min_periods=lookback).std()
    s_safe = s.where(s > 0)

    z = (b - m) / s_safe
    gap = (b - m).abs()

    upper_in = m + z_in * s
    lower_in = m - z_in * s
    upper_out = m + z_out * s
    lower_out = m - z_out * s

    out = pd.DataFrame(
        {
            "b": b,
            "m": m,
            "s": s,
            "z": z,
            "gap": gap,
            "upper_in": upper_in,
            "lower_in": lower_in,
            "upper_out": upper_out,
            "lower_out": lower_out,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_in, z_out, min_gap, hold_max):
    ind = indicators(df_a, df_b, lookback, z_in, z_out, min_gap, hold_max)

    z = ind["z"]
    gap = ind["gap"]
    valid = ind["m"].notna() & ind["s"].notna() & (ind["s"] > 0)

    n = len(ind.index)
    entries_long = pd.Series(False, index=ind.index)
    exits_long = pd.Series(False, index=ind.index)
    entries_short = pd.Series(False, index=ind.index)
    exits_short = pd.Series(False, index=ind.index)

    z_vals = z.to_numpy()
    gap_vals = gap.to_numpy()
    valid_vals = valid.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        gi = gap_vals[i]

        if position == 0:
            if zi <= -z_in and gi >= min_gap:
                entries_long.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_in and gi >= min_gap:
                entries_short.iat[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) <= z_out or bars_in_pos >= hold_max:
                exits_long.iat[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= z_out or bars_in_pos >= hold_max:
                exits_short.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short