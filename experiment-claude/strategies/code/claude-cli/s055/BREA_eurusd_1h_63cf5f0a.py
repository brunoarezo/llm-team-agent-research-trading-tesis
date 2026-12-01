import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_max_atr": (0.3, 2.0, "float"),
    "hold_max": (4, 20, "int"),
}


def _daily_key(df):
    # Clave de día (fecha, sin hora) para agrupar barras de la misma sesión.
    return df.index.normalize()


def _asian_range(df):
    # Rango asiático: max/min de las barras con hora en [0, 7), fijado desde
    # la barra de las 07:00 en adelante (no usa nada posterior a las 06:00).
    hour = df.index.hour
    grp = _daily_key(df)

    asian_mask = hour < 7
    high_asian_only = df["high"].where(asian_mask)
    low_asian_only = df["low"].where(asian_mask)

    running_high = high_asian_only.groupby(grp).cummax()
    running_low = low_asian_only.groupby(grp).cummin()

    # ffill dentro del día: solo propaga hacia adelante en el tiempo,
    # nunca usa barras futuras.
    asian_high = running_high.groupby(grp).ffill()
    asian_low = running_low.groupby(grp).ffill()

    return asian_high, asian_low


def indicators(df, atr_n, rango_max_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    asian_high, asian_low = _asian_range(df)
    asian_range = asian_high - asian_low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_threshold = rango_max_atr * atr

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["atr"] = atr
    out["atr_threshold"] = atr_threshold
    return out


def generate_signals(df, atr_n, rango_max_atr, hold_max):
    ind = indicators(df, atr_n, rango_max_atr, hold_max)

    hour = df.index.hour
    grp = _daily_key(df)
    close = df["close"]

    asian_high = ind["asian_high"]
    asian_range = ind["asian_range"]
    atr_threshold = ind["atr_threshold"]

    entry_window = (hour >= 7) & (hour < 12)
    compressed = asian_range < atr_threshold
    breakout_raw = (
        entry_window
        & compressed
        & (close > asian_high)
        & asian_high.notna()
        & atr_threshold.notna()
    )

    # Solo la primera barra de ruptura de cada día activa la entrada.
    occurrence = breakout_raw.groupby(grp).cumsum()
    entries = breakout_raw & (occurrence == 1)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    asian_high_arr = asian_high.to_numpy()
    hour_arr = hour.to_numpy()
    date_arr = grp.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    entry_date = None

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            failed_breakout = close_arr[i] < asian_high_arr[i]
            time_exit = hour_arr[i] >= 16
            hold_exit = bars_held >= hold_max
            new_day = date_arr[i] != entry_date  # salvaguarda de robustez
            if failed_breakout or time_exit or hold_exit or new_day:
                exits_arr[i] = True
                in_position = False
                entry_bar = -1
                entry_date = None

        if not in_position and entries_arr[i]:
            in_position = True
            entry_bar = i
            entry_date = date_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits