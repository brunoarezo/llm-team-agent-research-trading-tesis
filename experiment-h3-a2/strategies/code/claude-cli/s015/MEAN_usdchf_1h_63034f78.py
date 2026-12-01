import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z": (1.0, 4.0, "float"),
    "range_mult": (1.0, 3.0, "float"),
    "lookback_sessions": (20, 90, "int"),
    "max_hold_bars": (2, 12, "int"),
    "session_end_hour": (14, 20, "int"),
}


def _hourly_stats(df, lookback_sessions):
    """Para cada barra, calcula la media y desviación de los retornos y del
    rango de barras previas que cayeron en la misma hora del día, usando
    solo información pasada (excluye la barra actual)."""
    ret = df["close"].pct_change()
    rng = (df["high"] - df["low"]) / df["close"].shift(1)

    hour = df.index.hour
    max_bars_per_hour_window = lookback_sessions * 3  # margen amplio de barras por hora

    ret_mean = pd.Series(index=df.index, dtype=float)
    ret_std = pd.Series(index=df.index, dtype=float)
    rng_mean = pd.Series(index=df.index, dtype=float)

    ret_vals = ret.values
    rng_vals = rng.values
    hour_vals = hour.values
    n = len(df)

    # Para cada hora del día, procesamos su subsecuencia de índices en orden
    # y usamos una ventana móvil de las últimas `lookback_sessions`
    # observaciones ANTERIORES a la barra actual (sin incluirla).
    unique_hours = np.unique(hour_vals)
    for h in unique_hours:
        idxs = np.where(hour_vals == h)[0]
        r_series = pd.Series(ret_vals[idxs])
        g_series = pd.Series(rng_vals[idxs])
        # shift(1) para excluir la propia barra actual del cálculo de sus stats
        r_mean_roll = r_series.shift(1).rolling(lookback_sessions, min_periods=5).mean()
        r_std_roll = r_series.shift(1).rolling(lookback_sessions, min_periods=5).std()
        g_mean_roll = g_series.shift(1).rolling(lookback_sessions, min_periods=5).mean()

        ret_mean.iloc[idxs] = r_mean_roll.values
        ret_std.iloc[idxs] = r_std_roll.values
        rng_mean.iloc[idxs] = g_mean_roll.values

    return ret, ret_mean, ret_std, rng, rng_mean


def indicators(df, z, range_mult, lookback_sessions, max_hold_bars, session_end_hour):
    ret, ret_mean, ret_std, rng, rng_mean = _hourly_stats(df, lookback_sessions)

    ret_std_safe = ret_std.replace(0, np.nan)
    norm_ret = (ret - ret_mean) / ret_std_safe

    rng_mean_safe = rng_mean.replace(0, np.nan)
    rng_ratio = rng / rng_mean_safe

    hour = df.index.hour
    in_window = (hour >= 7) & (hour < session_end_hour)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_mean_hour"] = ret_mean
    out["ret_std_hour"] = ret_std
    out["norm_ret"] = norm_ret
    out["rng"] = rng
    out["rng_mean_hour"] = rng_mean
    out["rng_ratio"] = rng_ratio
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, z, range_mult, lookback_sessions, max_hold_bars, session_end_hour):
    ind = indicators(df, z, range_mult, lookback_sessions, max_hold_bars, session_end_hour)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dislocation = (
        ind["in_window"].astype(bool)
        & (ind["norm_ret"] < -z)
        & (ind["rng_ratio"] > range_mult)
        & ind["norm_ret"].notna()
        & ind["rng_ratio"].notna()
    )

    hour = df.index.hour
    close = df["close"].values
    n = len(df)

    in_position = False
    entry_bar_idx = -1
    prev_close_at_entry = np.nan
    bars_held = 0

    dis_vals = dislocation.values
    close_prev = df["close"].shift(1).values

    for i in range(n):
        if not in_position:
            if dis_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_bar_idx = i
                prev_close_at_entry = close_prev[i]  # cierre previo a la barra de dislocación
                bars_held = 0
        else:
            bars_held += 1
            recovered = (not np.isnan(prev_close_at_entry)) and (close[i] >= prev_close_at_entry)
            timed_out = bars_held >= max_hold_bars
            session_cutoff = hour[i] >= session_end_hour

            if recovered or timed_out or session_cutoff:
                exits.iloc[i] = True
                in_position = False
                entry_bar_idx = -1
                prev_close_at_entry = np.nan
                bars_held = 0

    return entries, exits