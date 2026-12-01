import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pen": (0.1, 1.0, "float"),
    "ventana_h": (1, 8, "int"),
    "hold_max": (2, 30, "int"),
    "avg_len": (5, 40, "int"),
    "rechazo_frac": (0.1, 0.9, "float"),
}

# Sesión asiática fija (UTC): 00:00 - 07:00. Londres abre justo después.
_ASIA_START_H = 0.0
_ASIA_END_H = 7.0


def indicators(df, pen, ventana_h, hold_max, avg_len, rechazo_frac):
    idx = df.index
    # Hora fraccional del día sin usar timedeltas (evita el total_seconds del fallo previo)
    hour = idx.hour + idx.minute / 60.0
    date = idx.normalize()

    in_asia = (hour >= _ASIA_START_H) & (hour < _ASIA_END_H)

    asia_high = pd.Series(np.where(in_asia, df["high"].to_numpy(), np.nan), index=idx)
    asia_low = pd.Series(np.where(in_asia, df["low"].to_numpy(), np.nan), index=idx)

    # Agregados diarios del rango asiático, calculados solo con barras de esa ventana
    daily_high = asia_high.groupby(date).max()
    daily_low = asia_low.groupby(date).min()
    daily_R = daily_high - daily_low
    # Media de R de días PREVIOS (shift(1)): nunca incluye el día actual
    daily_R_avg = daily_R.rolling(avg_len, min_periods=avg_len).mean().shift(1)

    date_series = pd.Series(date, index=idx)
    high_a_full = date_series.map(daily_high)
    low_a_full = date_series.map(daily_low)
    R_full = date_series.map(daily_R)
    R_avg_full = date_series.map(daily_R_avg)

    after_asia = hour >= _ASIA_END_H
    in_window = after_asia & (hour < (_ASIA_END_H + ventana_h))

    # Solo se revela high_a/low_a/R una vez que la sesión asiática de HOY ya cerró
    # (para cualquier barra con after_asia=True, todas las barras de la sesión de
    # ese mismo día ya quedaron atrás en el tiempo, así que no hay fuga de futuro).
    high_a = pd.Series(np.where(after_asia, high_a_full.to_numpy(dtype=float), np.nan), index=idx)
    low_a = pd.Series(np.where(after_asia, low_a_full.to_numpy(dtype=float), np.nan), index=idx)
    R = pd.Series(np.where(after_asia, R_full.to_numpy(dtype=float), np.nan), index=idx)
    R_avg = pd.Series(np.where(after_asia, R_avg_full.to_numpy(dtype=float), np.nan), index=idx)

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    penetration = (low_a - df["low"]) / R.replace(0, np.nan)
    rejection_frac = (df["close"] - df["low"]) / bar_range

    out = pd.DataFrame(index=idx)
    out["high_a"] = high_a
    out["low_a"] = low_a
    out["R"] = R
    out["R_avg"] = R_avg
    out["in_window"] = in_window.astype(int)
    out["penetration"] = penetration
    out["rejection_frac"] = rejection_frac
    return out


def generate_signals(df, pen, ventana_h, hold_max, avg_len, rechazo_frac):
    ind = indicators(df, pen, ventana_h, hold_max, avg_len, rechazo_frac)

    raw_entry = (
        (ind["in_window"] == 1)
        & ind["low_a"].notna()
        & ind["R"].notna()
        & ind["R_avg"].notna()
        & (df["low"] < (ind["low_a"] - pen * ind["R"]))
        & ((df["close"] - df["low"]) > rechazo_frac * (df["high"] - df["low"]))
        & (ind["R"] > ind["R_avg"])
    )

    n = len(df)
    low_arr = df["low"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)
    low_a_arr = ind["low_a"].to_numpy(dtype=float)
    R_arr = ind["R"].to_numpy(dtype=float)
    raw_entry_arr = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_R = np.nan
    entry_low_a = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_low - pen * entry_R
            hit_target = (not np.isnan(entry_low_a)) and (close_arr[i] >= entry_low_a)
            hit_stop = low_arr[i] <= stop_level
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
        else:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_arr[i]
                entry_R = R_arr[i]
                entry_low_a = low_a_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits