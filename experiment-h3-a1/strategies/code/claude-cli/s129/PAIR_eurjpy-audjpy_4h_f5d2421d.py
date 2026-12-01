import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "max_hold": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_hold):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    vol_window = 4 * ventana
    vol_median = spread_std.rolling(vol_window, min_periods=vol_window).median()
    vol_ok = (spread_std > vol_median).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_median": vol_median,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_hold)
    z = ind["zscore"].values
    vol_ok = ind["vol_ok"].values

    n = len(z)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    hold_count = 0

    for i in range(1, n):
        zi = z[i]
        zi_prev = z[i - 1]

        if np.isnan(zi) or np.isnan(zi_prev):
            continue

        cross_below = (zi_prev >= -entry_z) and (zi < -entry_z)
        cross_above = (zi_prev <= entry_z) and (zi > entry_z)

        if position == 0:
            if vol_ok[i] and cross_below and not cross_above:
                entries_long[i] = True
                position = 1
                hold_count = 0
            elif vol_ok[i] and cross_above and not cross_below:
                entries_short[i] = True
                position = -1
                hold_count = 0

        elif position == 1:
            hold_count += 1
            reverted = abs(zi) < exit_z
            broke_down = zi < -stop_z
            timed_out = hold_count >= max_hold
            if reverted or broke_down or timed_out:
                exits_long[i] = True
                position = 0
                hold_count = 0

        elif position == -1:
            hold_count += 1
            reverted = abs(zi) < exit_z
            broke_up = zi > stop_z
            timed_out = hold_count >= max_hold
            if reverted or broke_up or timed_out:
                exits_short[i] = True
                position = 0
                hold_count = 0

    idx = ind.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )