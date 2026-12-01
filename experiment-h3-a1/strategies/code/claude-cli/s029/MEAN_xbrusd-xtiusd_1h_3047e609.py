import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zscore_lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_hold": (5, 100, "int"),
    "min_vol": (0.1, 0.9, "float"),
}


def indicators(df_a, df_b, zscore_lookback, entry_z, exit_z, max_hold, min_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Normalizar cada log-precio dentro de la ventana (z-score propio),
    # usando solo datos hasta la barra actual.
    mean_a = log_a.rolling(zscore_lookback, min_periods=zscore_lookback).mean()
    std_a = log_a.rolling(zscore_lookback, min_periods=zscore_lookback).std()
    mean_b = log_b.rolling(zscore_lookback, min_periods=zscore_lookback).mean()
    std_b = log_b.rolling(zscore_lookback, min_periods=zscore_lookback).std()

    norm_a = (log_a - mean_a) / std_a.replace(0.0, np.nan)
    norm_b = (log_b - mean_b) / std_b.replace(0.0, np.nan)

    spread = norm_a - norm_b

    spread_mean = spread.rolling(zscore_lookback, min_periods=zscore_lookback).mean()
    spread_std = spread.rolling(zscore_lookback, min_periods=zscore_lookback).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # Mediana histórica de la dispersión del spread, expansiva y causal,
    # para filtrar ventanas con volatilidad degenerada.
    spread_std_median = spread_std.expanding(min_periods=zscore_lookback).median()

    vol_ratio = spread_std / spread_std_median.replace(0.0, np.nan)
    vol_ok = vol_ratio >= min_vol

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["spread_std_median"] = spread_std_median
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, zscore_lookback, entry_z, exit_z, max_hold, min_vol):
    ind = indicators(df_a, df_b, zscore_lookback, entry_z, exit_z, max_hold, min_vol)

    zscore = ind["zscore"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = zscore.notna() & vol_ok

    entries_long = valid & (zscore < -entry_z)
    entries_short = valid & (zscore > entry_z)

    # Exclusividad por construcción: entry_z > 0, por lo que z no puede
    # estar simultáneamente por debajo de -entry_z y por encima de +entry_z.

    exit_band = zscore.abs() <= exit_z
    exits_signal = zscore.notna() & exit_band

    n = len(df_a)
    exits_long = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    entries_long_arr = entries_long.to_numpy()
    entries_short_arr = entries_short.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    exits_long_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_long:
            bars_in_pos += 1
            if exits_signal_arr[i] or bars_in_pos >= max_hold:
                exits_long_arr[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if exits_signal_arr[i] or bars_in_pos >= max_hold:
                exits_short_arr[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if entries_long_arr[i]:
                in_long = True
                bars_in_pos = 0
            elif entries_short_arr[i]:
                in_short = True
                bars_in_pos = 0

    exits_long = pd.Series(exits_long_arr, index=df_a.index)
    exits_short = pd.Series(exits_short_arr, index=df_a.index)

    # No emitir una nueva entrada en la misma barra en que ya hay posición
    # abierta desde antes (evita solaparse con la señal cruda de entrada).
    entries_long = entries_long & ~entries_short
    entries_short = entries_short & ~entries_long

    return entries_long, exits_long, entries_short, exits_short