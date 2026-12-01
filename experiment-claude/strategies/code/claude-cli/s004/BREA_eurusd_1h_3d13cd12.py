import pandas as pd
import numpy as np
import math

# Horarios fijos de la sesión (hora de servidor), definidos por la idea de
# trading y no como parámetros libres: rango asiático 00:00-07:00, ventana de
# entrada 07:00-12:00, cierre forzado a partir de las 16:00.
ASIAN_START_HOUR = 0
ASIAN_END_HOUR = 7
ENTRY_END_HOUR = 12
EXIT_HOUR = 16

PARAM_SPACE = {
    "buffer_atr": (0.05, 1.0, "float"),
    "atr_window": (5, 30, "int"),
    "range_max_atr": (0.5, 5.0, "float"),
    "stop_atr": (0.3, 3.0, "float"),
    "target_atr": (0.5, 5.0, "float"),
}


def _atr(df, atr_window):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_window).mean()


def _asian_range(df):
    hours = df.index.hour
    day = pd.Series(df.index.date, index=df.index)
    is_asian = (hours >= ASIAN_START_HOUR) & (hours < ASIAN_END_HOUR)

    high_masked = df["high"].where(is_asian)
    low_masked = df["low"].where(is_asian)

    # Máximo/mínimo acumulado por día usando solo barras asiáticas ya
    # cerradas; luego se propaga hacia adelante (ffill) dentro del mismo día
    # para que quede fijo desde la última barra asiática hasta el cierre.
    asian_high = high_masked.groupby(day).cummax().groupby(day).ffill()
    asian_low = low_masked.groupby(day).cummin().groupby(day).ffill()
    return asian_high, asian_low


def indicators(df, buffer_atr, atr_window, range_max_atr, stop_atr, target_atr):
    atr = _atr(df, atr_window)
    asian_high, asian_low = _asian_range(df)
    asian_range = asian_high - asian_low
    upper_threshold = asian_high + buffer_atr * atr
    range_limit = range_max_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["upper_threshold"] = upper_threshold
    out["range_limit"] = range_limit
    return out


def generate_signals(df, buffer_atr, atr_window, range_max_atr, stop_atr, target_atr):
    ind = indicators(df, buffer_atr, atr_window, range_max_atr, stop_atr, target_atr)
    asian_high = ind["asian_high"]
    asian_range = ind["asian_range"]
    atr = ind["atr"]
    upper_threshold = ind["upper_threshold"]
    range_limit = ind["range_limit"]

    close = df["close"].to_numpy()
    hours = df.index.hour.to_numpy()
    day = df.index.date

    asian_high_v = asian_high.to_numpy()
    asian_range_v = asian_range.to_numpy()
    atr_v = atr.to_numpy()
    upper_threshold_v = upper_threshold.to_numpy()
    range_limit_v = range_limit.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_day = None

    for i in range(n):
        h = hours[i]
        d = day[i]
        c = close[i]

        if in_position:
            exit_now = False
            # Salvaguarda: nunca mantener de un día para otro.
            if d != entry_day or h >= EXIT_HOUR:
                exit_now = True
            elif not math.isnan(entry_atr):
                if c <= entry_price - stop_atr * entry_atr:
                    exit_now = True
                elif c >= entry_price + target_atr * entry_atr:
                    exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_day = None
                continue

        if not in_position:
            in_entry_window = (h >= ASIAN_END_HOUR) and (h < ENTRY_END_HOUR)
            if not in_entry_window:
                continue

            a_high = asian_high_v[i]
            a_range = asian_range_v[i]
            a = atr_v[i]
            u_thr = upper_threshold_v[i]
            r_lim = range_limit_v[i]

            if (
                not np.isnan(a_high)
                and not np.isnan(a_range)
                and not np.isnan(a)
                and not np.isnan(c)
                and a_range < r_lim
                and c > u_thr
            ):
                entries[i] = True
                in_position = True
                entry_price = c
                entry_atr = a
                entry_day = d

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits