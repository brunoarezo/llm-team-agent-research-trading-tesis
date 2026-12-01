import pandas as pd
import numpy as np

# Ventana fija (no es un parámetro libre porque no cambia la forma de la
# señal, solo cuánta historia se usa para el percentil de compresión).
_LOOKBACK_DAYS = 20
_MIN_DAYS = 5

PARAM_SPACE = {
    "brk": (0.05, 0.6, "float"),      # múltiplo del rango asiático exigido para confirmar ruptura
    "comp": (10.0, 60.0, "float"),    # percentil máximo de compresión (0-100)
    "sma_n": (10, 100, "int"),        # periodo de la media móvil de tendencia
    "stop": (0.1, 1.2, "float"),      # múltiplo del rango asiático para el stop
    "hold_max": (2, 20, "int"),       # barras máximas en posición
}


def _session_keys(df):
    hour = df.index.hour
    day = pd.Series(df.index.normalize(), index=df.index)
    return hour, day


def indicators(df, brk, comp, sma_n, stop, hold_max):
    hour, day = _session_keys(df)

    asian_mask = (hour >= 0) & (hour <= 6)

    high_masked = df["high"].where(asian_mask)
    low_masked = df["low"].where(asian_mask)

    # cummax/cummin dentro de cada día: causal por construcción. Durante
    # 00:00-06:00 crece con cada barra asiática; a partir de las 07:00 queda
    # congelado en el valor final de la sesión (cummax/cummin arrastran el
    # último valor válido sobre los NaN posteriores, sin mirar hacia
    # adelante).
    asian_high = high_masked.groupby(day).cummax()
    asian_low = low_masked.groupby(day).cummin()

    range_width = asian_high - asian_low
    range_pct = range_width / df["close"]

    sma = df["close"].rolling(sma_n, min_periods=sma_n).mean()

    breakout_level = asian_high + brk * range_width
    stop_level = asian_high - stop * range_width

    # Serie diaria (una fila por día) con el ratio ya finalizado, tomado en
    # la barra de las 06:00 (última barra de la sesión asiática).
    hour6_mask = hour == 6
    day_ratio = range_pct[hour6_mask].copy()
    day_ratio.index = df.index[hour6_mask].normalize()
    day_ratio = day_ratio.sort_index()

    # Percentil histórico calculado SOLO con días anteriores (shift(1)):
    # el umbral de un día no depende nunca de ese mismo día ni de días
    # futuros.
    threshold_by_day = (
        day_ratio.rolling(_LOOKBACK_DAYS, min_periods=_MIN_DAYS)
        .quantile(comp / 100.0)
        .shift(1)
    )

    day_key = pd.Series(df.index.normalize(), index=df.index)
    comp_threshold = day_key.map(threshold_by_day)

    out = pd.DataFrame(
        {
            "asian_high": asian_high,
            "asian_low": asian_low,
            "range_width": range_width,
            "range_pct": range_pct,
            "sma": sma,
            "breakout_level": breakout_level,
            "stop_level": stop_level,
            "comp_threshold": comp_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, brk, comp, sma_n, stop, hold_max):
    ind = indicators(df, brk, comp, sma_n, stop, hold_max)
    hour, day = _session_keys(df)

    window_mask = (hour >= 7) & (hour <= 12)

    comp_ok = ind["range_pct"] < ind["comp_threshold"]
    trend_ok = df["close"] > ind["sma"]
    breakout_ok = df["close"] > ind["breakout_level"]
    valid = (
        ind["range_width"].notna()
        & ind["sma"].notna()
        & ind["comp_threshold"].notna()
    )

    candidate = (window_mask & comp_ok & trend_ok & breakout_ok & valid).to_numpy()

    n = len(df)
    close = df["close"].to_numpy()
    asian_high_arr = ind["asian_high"].to_numpy()
    range_width_arr = ind["range_width"].to_numpy()
    day_arr = day.to_numpy()
    hour_arr = hour.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_day = None
    entered_today = False
    last_day = None

    for i in range(n):
        if day_arr[i] != last_day:
            last_day = day_arr[i]
            entered_today = False

        if in_position:
            bars_held = i - entry_i
            stop_lvl_now = asian_high_arr[i] - stop * range_width_arr[i]
            time_exit = hour_arr[i] == 20
            stop_exit = (not np.isnan(stop_lvl_now)) and (close[i] < stop_lvl_now)
            hold_exit = bars_held >= hold_max
            day_changed = day_arr[i] != entry_day

            if time_exit or stop_exit or hold_exit or day_changed:
                exits_arr[i] = True
                in_position = False
                entry_i = -1
                entry_day = None
            continue

        if (not entered_today) and candidate[i]:
            entries_arr[i] = True
            in_position = True
            entry_i = i
            entry_day = day_arr[i]
            entered_today = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits