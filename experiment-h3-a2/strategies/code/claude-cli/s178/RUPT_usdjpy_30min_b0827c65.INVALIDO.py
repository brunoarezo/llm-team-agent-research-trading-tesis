import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_asia_ini": (0, 5, "int"),        # hora UTC de inicio de la ventana de rango asiático
    "hora_londres": (6, 11, "int"),        # hora UTC de apertura de Londres (fin de ventana asiática)
    "rango_n": (5, 30, "int"),             # nº de barras de 30min para el ATR de referencia
    "umbral_compresion": (0.3, 3.0, "float"),  # rango_asia_max / ATR <= umbral -> "atascado"
    "hold_bars": (2, 20, "int"),           # barras de 30min mantenidas tras la entrada
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_asia_ini, hora_londres, rango_n, umbral_compresion, hold_bars):
    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    tr = _true_range(df)
    atr = tr.rolling(window=rango_n, min_periods=rango_n).mean()

    asian_window = (hour >= hora_asia_ini) & (hour < hora_londres)

    high_in_window = df["high"].where(asian_window)
    low_in_window = df["low"].where(asian_window)

    # cummax/cummin por día: solo usan barras ya cerradas del propio día
    # (dentro y antes de la ventana asiática), nunca barras futuras.
    asian_high = high_in_window.groupby(day).cummax()
    asian_low = low_in_window.groupby(day).cummin()

    range_width = asian_high - asian_low
    compression_ratio = range_width / atr

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["range_width"] = range_width
    out["compression_ratio"] = compression_ratio
    return out


def generate_signals(df, hora_asia_ini, hora_londres, rango_n, umbral_compresion, hold_bars):
    ind = indicators(df, hora_asia_ini, hora_londres, rango_n, umbral_compresion, hold_bars)

    idx = df.index
    hour = idx.hour
    day = idx.normalize()
    close = df["close"]

    asian_high = ind["asian_high"]
    compression_ratio = ind["compression_ratio"]

    # primera barra cerrada desde la apertura de Londres, una por día
    london_window = pd.Series(hour >= hora_londres, index=idx)
    london_count = london_window.groupby(day).cumsum()
    first_london_bar = london_window & (london_count == 1)

    valid = asian_high.notna() & compression_ratio.notna()
    compressed = compression_ratio <= umbral_compresion
    breakout = close > asian_high

    entries_raw = (first_london_bar & valid & compressed & breakout).to_numpy()

    close_arr = close.to_numpy()
    asian_high_arr = asian_high.to_numpy()
    n = len(df)

    entries_final = np.zeros(n, dtype=bool)
    exits_final = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            ah = asian_high_arr[i]
            invalidated = (not np.isnan(ah)) and (close_arr[i] < ah)
            if bars_held >= hold_bars or invalidated:
                exits_final[i] = True
                in_position = False
                entry_i = -1
                continue

        if (not in_position) and entries_raw[i]:
            entries_final[i] = True
            in_position = True
            entry_i = i

    entries = pd.Series(entries_final, index=idx)
    exits = pd.Series(exits_final, index=idx)
    return entries, exits