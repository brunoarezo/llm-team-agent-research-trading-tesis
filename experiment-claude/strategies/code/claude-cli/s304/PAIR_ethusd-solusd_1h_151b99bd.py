import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "vol_window": (10, 80, "int"),
    "stat_window": (30, 300, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _norm_momentum(df, lookback, vol_window):
    log_ret = np.log(df["close"]).diff()
    cum_log_ret = log_ret.rolling(lookback).sum()
    vol = log_ret.rolling(vol_window).std()
    z = cum_log_ret / vol.replace(0.0, np.nan)
    return z


def indicators(df_a, df_b, lookback, vol_window, stat_window, z_entry, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    z_a = _norm_momentum(a, lookback, vol_window)
    z_b = _norm_momentum(b, lookback, vol_window)

    d = z_a - z_b
    d_mean = d.rolling(stat_window).mean()
    d_std = d.rolling(stat_window).std()

    d_zscore = (d - d_mean) / d_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["d"] = d
    out["d_mean"] = d_mean
    out["d_std"] = d_std
    out["d_zscore"] = d_zscore
    return out


def generate_signals(df_a, df_b, lookback, vol_window, stat_window, z_entry, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_window, stat_window, z_entry, hold_max)

    d = ind["d"]
    d_mean = ind["d_mean"]
    d_std = ind["d_std"]

    # Materializar todo con la barra previa cerrada: nunca usar el valor actual
    # para decidir sobre la barra actual.
    d_prev = d.shift(1)
    d_mean_prev = d_mean.shift(1)
    d_std_prev = d_std.shift(1)

    valid = d_prev.notna() & d_mean_prev.notna() & d_std_prev.notna() & (d_std_prev > 0)

    upper = d_mean_prev + z_entry * d_std_prev
    lower = d_mean_prev - z_entry * d_std_prev

    # Spread BARATO: d muy por debajo de su media -> largo spread (comprar A, vender B)
    raw_long_entry = valid & (d_prev < lower)
    # Spread CARO: d muy por encima de su media -> corto spread (vender A, comprar B)
    raw_short_entry = valid & (d_prev > upper)

    # Salida por cruce de cero relativo a la media (|d - media| < 0.25 * desviación
    # implícita de la media, usando el umbral absoluto 0.25 tal como especifica
    # la idea sobre el propio diferencial d).
    exit_band = valid & (d_prev.sub(d_mean_prev).abs() < 0.25)

    n = len(d)
    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    rle = raw_long_entry.to_numpy()
    rse = raw_short_entry.to_numpy()
    exb = exit_band.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if rle[i] and not rse[i]:
                long_entries[i] = True
                position = 1
                bars_in_pos = 0
            elif rse[i] and not rle[i]:
                short_entries[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exb[i] or bars_in_pos >= hold_max:
                long_exits[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exb[i] or bars_in_pos >= hold_max:
                short_exits[i] = True
                position = 0
                bars_in_pos = 0

    long_entries = pd.Series(long_entries, index=d.index)
    long_exits = pd.Series(long_exits, index=d.index)
    short_entries = pd.Series(short_entries, index=d.index)
    short_exits = pd.Series(short_exits, index=d.index)

    return long_entries, long_exits, short_entries, short_exits