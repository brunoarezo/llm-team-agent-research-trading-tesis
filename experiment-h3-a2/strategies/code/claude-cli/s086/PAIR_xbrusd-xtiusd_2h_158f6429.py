import numpy as np
import pandas as pd

PARAM_SPACE = {
    "anchor_n": (40, 400, "int"),
    "entry_z": (1.0, 2.2, "float"),
    "exit_z": (0.2, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, anchor_n, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(anchor_n, min_periods=anchor_n).mean()
    std = spread.rolling(anchor_n, min_periods=anchor_n).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    # Cuantil extremo alto de la volatilidad reciente (ventana corta, causal),
    # para filtrar los re-anclajes estructurales del diferencial.
    vol_lookback = max(anchor_n // 4, 10)
    vol_rank = std.rolling(vol_lookback, min_periods=vol_lookback).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, anchor_n, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, anchor_n, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    z_prev = z.shift(1)

    valid = z.notna() & z_prev.notna() & vol_rank.notna()
    not_extreme_vol = vol_rank < 0.90

    cross_down = (z < -entry_z) & (z_prev >= -entry_z)
    cross_up = (z > entry_z) & (z_prev <= entry_z)

    entries_long = valid & not_extreme_vol & cross_down
    entries_short = valid & not_extreme_vol & cross_up

    # Nunca ambas a la vez (por construcción son mutuamente excluyentes,
    # pero se refuerza explícitamente).
    conflict = entries_long & entries_short
    entries_long = entries_long & ~conflict
    entries_short = entries_short & ~conflict

    exits_long = z.notna() & ((z > -exit_z) | (z < -stop_z))
    exits_short = z.notna() & ((z < exit_z) | (z > stop_z))

    n = len(z)
    entries_long_arr = entries_long.to_numpy()
    entries_short_arr = entries_short.to_numpy()
    exits_long_arr = exits_long.to_numpy()
    exits_short_arr = exits_short.to_numpy()

    out_entries_long = np.zeros(n, dtype=bool)
    out_exits_long = np.zeros(n, dtype=bool)
    out_entries_short = np.zeros(n, dtype=bool)
    out_exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if entries_long_arr[i]:
                position = 1
                bars_in_pos = 0
                out_entries_long[i] = True
            elif entries_short_arr[i]:
                position = -1
                bars_in_pos = 0
                out_entries_short[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exits_long_arr[i] or bars_in_pos >= hold_max:
                out_exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exits_short_arr[i] or bars_in_pos >= hold_max:
                out_exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long_s = pd.Series(out_entries_long, index=z.index)
    exits_long_s = pd.Series(out_exits_long, index=z.index)
    entries_short_s = pd.Series(out_entries_short, index=z.index)
    exits_short_s = pd.Series(out_exits_short, index=z.index)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s