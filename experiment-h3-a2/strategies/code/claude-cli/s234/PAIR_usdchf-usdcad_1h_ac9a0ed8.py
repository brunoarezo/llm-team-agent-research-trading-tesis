import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (4, 48, "int"),
    "vol_win": (50, 400, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, hold_max, vol_win):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    spread_std = spread.rolling(window=z_win, min_periods=z_win).std(ddof=0)

    spread_std_safe = spread_std.where(spread_std > 0.0)
    z = (spread - spread_mean) / spread_std_safe

    vol_median = spread_std.rolling(window=vol_win, min_periods=vol_win).median()

    hour = pd.Series(idx.hour, index=idx)
    in_window = (hour >= 7) & (hour < 15)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "vol_median": vol_median,
            "in_window": in_window.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, hold_max, vol_win):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, hold_max, vol_win)
    n = len(ind)

    z = np.asarray(ind["z"].to_numpy(), dtype=float).copy()
    spread_std = np.asarray(ind["spread_std"].to_numpy(), dtype=float).copy()
    vol_median = np.asarray(ind["vol_median"].to_numpy(), dtype=float).copy()
    in_window = np.asarray(ind["in_window"].to_numpy(), dtype=bool).copy()

    valid = (~np.isnan(z)) & (~np.isnan(vol_median)) & (~np.isnan(spread_std))
    regime_ok = valid & (spread_std > vol_median)

    cheap = regime_ok & in_window & (z <= -z_in)
    expensive = regime_ok & in_window & (z >= z_in)
    exit_cond = valid & (np.abs(z) <= z_out)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        just_exited = False

        if state == 1:
            bars_held += 1
            if exit_cond[i] or bars_held >= hold_max:
                exits_long[i] = True
                state = 0
                bars_held = 0
                just_exited = True
        elif state == -1:
            bars_held += 1
            if exit_cond[i] or bars_held >= hold_max:
                exits_short[i] = True
                state = 0
                bars_held = 0
                just_exited = True

        if state == 0 and not just_exited:
            if cheap[i] and not expensive[i]:
                entries_long[i] = True
                state = 1
                bars_held = 0
            elif expensive[i] and not cheap[i]:
                entries_short[i] = True
                state = -1
                bars_held = 0

    idx = ind.index
    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short