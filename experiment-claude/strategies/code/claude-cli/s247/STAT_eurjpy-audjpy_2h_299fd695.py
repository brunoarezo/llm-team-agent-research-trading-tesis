import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (50, 250, "int"),
    "z_entry": (1.0, 2.5, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "sd_cap": (1.5, 4.0, "float"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, sd_cap):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_mean = spread.rolling(lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(lookback, min_periods=lookback).std()

    z = (spread - spread_mean) / spread_std

    # Mediana móvil (causal, expanding hasta acumular 500 barras) de la
    # desviación estándar del residuo, para el filtro de estacionariedad.
    sd_median_500 = spread_std.rolling(500, min_periods=lookback).median()
    sd_ratio = spread_std / sd_median_500

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["sd_median_500"] = sd_median_500
    out["sd_ratio"] = sd_ratio
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, z_stop, sd_cap):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, sd_cap)
    z = ind["z"]
    sd_ratio = ind["sd_ratio"]

    valid = z.notna() & sd_ratio.notna()
    stationary = sd_ratio <= sd_cap

    cheap = valid & stationary & (z < -z_entry)
    rich = valid & stationary & (z > z_entry)

    near_zero = valid & (z.abs() < z_exit)
    blown_up = valid & (z.abs() > z_stop)

    long_entries = cheap
    short_entries = rich

    long_exits = near_zero | blown_up
    short_exits = near_zero | blown_up

    long_entries = long_entries & ~short_entries
    short_entries = short_entries & ~long_entries

    long_entries = long_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_entries = short_entries.fillna(False)
    short_exits = short_exits.fillna(False)

    return long_entries, long_exits, short_entries, short_exits