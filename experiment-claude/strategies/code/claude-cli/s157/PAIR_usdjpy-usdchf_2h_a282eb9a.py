import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    std = spread.rolling(window=lookback, min_periods=lookback).std().shift(1)

    valid = std.notna() & (std > 0)

    z = pd.Series(np.nan, index=spread.index)
    z[valid] = (spread[valid] - mean[valid]) / std[valid]

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "z": z,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    # bloqueo de reentrada: tras salir, no permitir la misma dirección
    # hasta que z haya cruzado la banda de salida (|z| >= z_exit) al menos una vez
    blocked_dir = 0
    crossed_since_exit = True

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if blocked_dir != 0:
                if abs(zi) >= z_exit:
                    crossed_since_exit = True
                    blocked_dir = 0

            if zi < -z_entry and blocked_dir != 1:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry and blocked_dir != -1:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = False

            if abs(zi) < z_exit:
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                    blocked_dir = 1
                else:
                    exits_short.iloc[i] = True
                    blocked_dir = -1
                crossed_since_exit = False
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short