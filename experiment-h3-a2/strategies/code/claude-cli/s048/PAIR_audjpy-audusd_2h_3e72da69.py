import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute_core(df_a, df_b, lookback, z_win):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retornos acumulados sobre 'lookback' barras (sin usar información futura)
    r1 = log_a - log_a.shift(lookback)
    r2 = log_b - log_b.shift(lookback)
    spread = r1 - r2

    spread_mean = spread.rolling(z_win).mean()
    spread_std = spread.rolling(z_win).std(ddof=0)
    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    return idx, r1, r2, spread, spread_mean, spread_std, z


def indicators(df_a, df_b, lookback, z_win, z_entry, z_exit, hold_max):
    idx, r1, r2, spread, spread_mean, spread_std, z = _compute_core(
        df_a, df_b, lookback, z_win
    )
    out = pd.DataFrame(index=idx)
    out["r1"] = r1
    out["r2"] = r2
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_win, z_entry, z_exit, hold_max):
    idx, r1, r2, spread, spread_mean, spread_std, z = _compute_core(
        df_a, df_b, lookback, z_win
    )

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_entry:
                state = 1
                bars_held = 0
                entries_long.iloc[i] = True
            elif zi > z_entry:
                state = -1
                bars_held = 0
                entries_short.iloc[i] = True
        else:
            bars_held += 1
            if state == 1:
                if abs(zi) < z_exit or bars_held >= hold_max:
                    exits_long.iloc[i] = True
                    state = 0
                    bars_held = 0
            elif state == -1:
                if abs(zi) < z_exit or bars_held >= hold_max:
                    exits_short.iloc[i] = True
                    state = 0
                    bars_held = 0

    return entries_long, exits_long, entries_short, exits_short