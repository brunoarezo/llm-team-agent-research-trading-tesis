import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "k": (1.0, 4.0, "float"),
    "n_impulso": (2, 10, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, ma_n, atr_n, k, n_impulso, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil del cierre y rango realizado (media de high-low), ambos
    # desplazados una barra para que la banda solo use información cerrada
    # hasta t-1.
    ma_close_raw = close.rolling(ma_n, min_periods=ma_n).mean()
    realized_range_raw = (high - low).rolling(atr_n, min_periods=atr_n).mean()

    ma_close_prev = ma_close_raw.shift(1)
    realized_range_prev = realized_range_raw.shift(1)
    lower_band = ma_close_prev - k * realized_range_prev

    # Recorrido acumulado de las últimas n_impulso barras (incluye la barra
    # actual, que ya está cerrada en el momento de evaluar).
    impulso = close - close.shift(n_impulso)

    # Posición del cierre dentro del rango de su propia barra: >0.5 implica
    # cierre en la mitad superior (primer signo de absorción).
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["ma_close"] = ma_close_raw
    out["realized_range"] = realized_range_raw
    out["lower_band"] = lower_band
    out["impulso"] = impulso
    out["close_position"] = close_position
    return out


def generate_signals(df, ma_n, atr_n, k, n_impulso, stop_atr):
    ind = indicators(df, ma_n, atr_n, k, n_impulso, stop_atr)

    # Copias explícitas: en pandas con copy-on-write, .to_numpy()/.values
    # puede devolver arrays de solo lectura; aquí solo se leen, nunca se
    # escriben in-place.
    close = df["close"].to_numpy(copy=True)
    lower_band = ind["lower_band"].to_numpy(copy=True)
    ma_close = ind["ma_close"].to_numpy(copy=True)
    impulso = ind["impulso"].to_numpy(copy=True)
    close_position = ind["close_position"].to_numpy(copy=True)
    realized_range = ind["realized_range"].to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Límite de barras en posición: constante fija (no es un parámetro libre,
    # no afecta a la búsqueda de hiperparámetros).
    hold_max = 20

    in_position = False
    bars_held = 0
    entry_price = np.nan
    entry_rr = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_atr * entry_rr

            if not np.isnan(close[i]) and close[i] <= stop_level:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue

            if not np.isnan(ma_close[i]) and close[i] > ma_close[i]:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue

            if bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue
        else:
            cond = (
                not np.isnan(lower_band[i])
                and not np.isnan(impulso[i])
                and not np.isnan(close_position[i])
                and not np.isnan(realized_range[i])
                and close[i] < lower_band[i]
                and impulso[i] < 0
                and close_position[i] > 0.5
            )
            if cond:
                entries[i] = True
                in_position = True
                bars_held = 0
                entry_price = close[i]
                entry_rr = realized_range[i]

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s