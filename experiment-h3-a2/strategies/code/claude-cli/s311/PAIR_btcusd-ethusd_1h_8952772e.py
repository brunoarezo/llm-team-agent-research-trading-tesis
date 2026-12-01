import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _log_ratio_z(df_a, df_b, z_win):
    close_a = df_a["close"]
    close_b = df_b["close"]
    log_ratio = np.log(close_a) - np.log(close_b)
    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std()
    z = (log_ratio - mean) / std.replace(0, np.nan)
    return log_ratio, mean, std, z


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    log_ratio, mean, std, z = _log_ratio_z(df_a, df_b, z_win)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["z_prev"] = z.shift(1)
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    log_ratio, mean, std, z = _log_ratio_z(df_a, df_b, z_win)
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zt = z_vals[i]
        zp = z_prev_vals[i]

        if np.isnan(zt) or np.isnan(zp):
            continue

        if position == 0:
            # spread barato: comprar A vender B -> largo spread
            if zt < -z_entry and zp > zt:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            # spread caro: posicion inversa -> corto spread
            elif zt > z_entry and zp < zt:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zt >= -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zt <= z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short