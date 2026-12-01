import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "act_min": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_core(df_a, df_b, lookback):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)
    vol_a = df_a["volume"].reindex(idx).astype(float)
    vol_b = df_b["volume"].reindex(idx).astype(float)

    s = np.log(close_a) - np.log(close_b)
    mean_s = s.rolling(window=lookback, min_periods=lookback).mean()
    std_s = s.rolling(window=lookback, min_periods=lookback).std()
    z = (s - mean_s) / std_s.replace(0.0, np.nan)

    vol_b_safe = vol_b.replace(0.0, np.nan)
    activity = vol_a / vol_b_safe
    med_activity = activity.rolling(window=lookback, min_periods=lookback).median()
    act_div = np.log(activity / med_activity.replace(0.0, np.nan))

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["spread_mean"] = mean_s
    out["spread_std"] = std_s
    out["zscore"] = z
    out["activity_ratio"] = activity
    out["activity_median"] = med_activity
    out["activity_divergence"] = act_div
    return out


def indicators(df_a, df_b, lookback, z_entry, z_exit, act_min, hold_max):
    return _compute_core(df_a, df_b, lookback)


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, act_min, hold_max):
    core = _compute_core(df_a, df_b, lookback)
    idx = core.index
    n = len(idx)

    # Copiamos explícitamente a arrays de numpy propios (no vistas de solo
    # lectura) antes de iterar, para evitar errores de asignación.
    z_arr = core["zscore"].to_numpy(copy=True)
    act_arr = core["activity_divergence"].to_numpy(copy=True)

    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z_i = z_arr[i]
        act_i = act_arr[i]
        valid = np.isfinite(z_i) and np.isfinite(act_i)

        if position != 0:
            bars_in_pos += 1
            z_valid_exit = np.isfinite(z_i) and (abs(z_i) < z_exit)
            time_exit = bars_in_pos >= hold_max
            if position == 1 and (z_valid_exit or time_exit):
                long_exit[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (z_valid_exit or time_exit):
                short_exit[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0 and valid:
            activity_ok = abs(act_i) > act_min
            if activity_ok and z_i < -z_entry:
                long_entry[i] = True
                position = 1
                bars_in_pos = 0
            elif activity_ok and z_i > z_entry:
                short_entry[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entry, index=idx)
    salidas_largo = pd.Series(long_exit, index=idx)
    entradas_corto = pd.Series(short_entry, index=idx)
    salidas_corto = pd.Series(short_exit, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto