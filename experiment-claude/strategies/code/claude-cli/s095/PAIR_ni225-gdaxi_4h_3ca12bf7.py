import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_n": (10, 80, "int"),
    "norm_win": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback_n, norm_win, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retorno logarítmico acumulado sobre lookback_n barras (usa solo datos pasados/actuales)
    ret_a = log_a - log_a.shift(lookback_n)
    ret_b = log_b - log_b.shift(lookback_n)

    spread = ret_a - ret_b

    spread_mean = spread.rolling(window=norm_win, min_periods=norm_win).mean()
    spread_std = spread.rolling(window=norm_win, min_periods=norm_win).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, lookback_n, norm_win, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback_n, norm_win, entry_z, exit_z, hold_max)
    z = ind["zscore"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin dato válido: no se puede evaluar, mantener estado sin señales
            if position != 0:
                bars_in_pos += 1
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
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short