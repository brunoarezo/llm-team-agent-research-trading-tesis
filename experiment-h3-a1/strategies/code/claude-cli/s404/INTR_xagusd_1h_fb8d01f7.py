import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (0, 12, "int"),
    "duracion_barras": (1, 4, "int"),
    "ret_max_prev": (0.5, 2.5, "float"),
    "vol_lookback": (5, 50, "int"),
    "stop_atr": (1.0, 3.0, "float"),
}


def indicators(df, hora_inicio, duracion_barras, ret_max_prev, vol_lookback, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # retorno de la sesion previa completa: 24 barras atras (1h timeframe -> 1 dia)
    ret_prev_session = close.shift(1) - close.shift(1 + 24)
    ret_prev_session_atr = ret_prev_session.abs() / atr14.shift(1)

    vol_mean = volume.rolling(vol_lookback, min_periods=vol_lookback).mean()
    vol_mean_shifted = vol_mean.shift(1)
    vol_median_hist = vol_mean_shifted.expanding(min_periods=vol_lookback).median()

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["ret_prev_session_atr"] = ret_prev_session_atr
    out["vol_mean_shifted"] = vol_mean_shifted
    out["vol_median_hist"] = vol_median_hist
    out["hour"] = hour
    return out


def generate_signals(df, hora_inicio, duracion_barras, ret_max_prev, vol_lookback, stop_atr):
    ind = indicators(df, hora_inicio, duracion_barras, ret_max_prev, vol_lookback, stop_atr)
    close = df["close"]
    hour = ind["hour"]

    is_window_start = hour == hora_inicio

    cond_ret = ind["ret_prev_session_atr"] < ret_max_prev
    cond_vol = ind["vol_mean_shifted"] < ind["vol_median_hist"]

    entries = is_window_start & cond_ret & cond_vol
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr14"]
    entry_idx_list = np.where(entries.values)[0]

    exit_mask = np.zeros(n, dtype=bool)

    for idx in entry_idx_list:
        entry_price = close.iloc[idx]
        atr_at_entry = atr.iloc[idx]
        if pd.isna(atr_at_entry):
            continue
        stop_level = entry_price - stop_atr * atr_at_entry
        time_exit_idx = min(idx + duracion_barras, n - 1)

        stop_hit_idx = None
        for j in range(idx + 1, time_exit_idx + 1):
            if close.iloc[j] <= stop_level:
                stop_hit_idx = j
                break

        if stop_hit_idx is not None:
            exit_mask[stop_hit_idx] = True
        else:
            exit_mask[time_exit_idx] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits