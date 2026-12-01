import pandas as pd
import numpy as np
import math

# Umbral fijo de convergencia para el cierre por reversión (no es un parámetro
# libre: es una constante estructural de la estrategia, tal y como la define
# la idea: "Cierre cuando |z| < 0.3").
EXIT_Z = 0.3

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "max_bars": (30, 400, "int"),
    "drift_max": (0.5, 4.0, "float"),
}


def _compute(df_a, df_b, lookback, drift_max):
    """Cálculo compartido de spread, z-score y filtro de deriva estructural."""
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    short_mean = spread.rolling(lookback, min_periods=lookback).mean()
    short_std = spread.rolling(lookback, min_periods=lookback).std()
    zscore = (spread - short_mean) / short_std.replace(0, np.nan)

    long_window = lookback * 3
    long_mean = spread.rolling(long_window, min_periods=long_window).mean()
    long_std = spread.rolling(long_window, min_periods=long_window).std()

    drift = (short_mean - long_mean) / long_std.replace(0, np.nan)
    stable = drift.abs() <= drift_max

    return spread, short_mean, short_std, zscore, long_mean, long_std, drift, stable


def indicators(df_a, df_b, lookback, entry_z, max_bars, drift_max):
    (spread, short_mean, short_std, zscore,
     long_mean, long_std, drift, stable) = _compute(df_a, df_b, lookback, drift_max)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["short_mean"] = short_mean
    out["short_std"] = short_std
    out["zscore"] = zscore
    out["long_mean"] = long_mean
    out["long_std"] = long_std
    out["drift"] = drift
    out["stable"] = stable.astype(float)
    return out


def generate_signals(df_a, df_b, lookback, entry_z, max_bars, drift_max):
    (spread, short_mean, short_std, zscore,
     long_mean, long_std, drift, stable) = _compute(df_a, df_b, lookback, drift_max)

    idx = df_a.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = zscore.to_numpy()
    stable_vals = stable.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        z = z_vals[i]
        st = bool(stable_vals[i])

        if position == 0:
            if math.isnan(z):
                continue
            if st and z < -entry_z:
                entries_long[i] = True
                position = 1
                entry_bar = i
            elif st and z > entry_z:
                entries_short[i] = True
                position = -1
                entry_bar = i
        else:
            bars_held = i - entry_bar
            converged = (not math.isnan(z)) and (abs(z) < EXIT_Z)
            time_exit = bars_held >= max_bars
            drift_exit = not st

            if converged or time_exit or drift_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entries_long, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(exits_long, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entries_short, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(exits_short, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto