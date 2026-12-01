import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "buffer_atr": (0.0, 1.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
}


def _asian_levels(df):
    """Máximo y mínimo de la sesión asiática (00:00-06:00 UTC) del día en
    curso, disponibles a partir de que la sesión termina (07:00 UTC en
    adelante). Se calculan usando solo información de barras ya cerradas del
    propio día, nunca del futuro."""
    hours = df.index.hour
    day = df.index.normalize()

    asia_mask = (hours >= 0) & (hours < 6)

    # Máximo/mínimo acumulado de la ventana asiática, calculado con
    # expanding() dentro de cada día: en cada barra asiática se conoce el
    # máximo/mínimo hasta esa barra inclusive (no futuro).
    high_masked = df["high"].where(asia_mask)
    low_masked = df["low"].where(asia_mask)

    asia_high_running = high_masked.groupby(day).cummax()
    asia_low_running = low_masked.groupby(day).cummin()

    # Se propaga hacia adelante dentro del día: una vez cerrada la barra de
    # las 05:00 (última asiática), ese valor queda fijo el resto del día.
    asia_high = asia_high_running.groupby(day).ffill()
    asia_low = asia_low_running.groupby(day).ffill()

    # Antes de que exista al menos una barra asiática cerrada ese día, no hay
    # rango definido.
    return asia_high, asia_low


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, buffer_atr, atr_n, hold_bars):
    asia_high, asia_low = _asian_levels(df)
    atr = _atr(df, atr_n)
    breakout_level = asia_high + buffer_atr * atr

    out = pd.DataFrame(index=df.index)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["atr"] = atr
    out["breakout_level"] = breakout_level
    out["close"] = df["close"]
    return out


def generate_signals(df, buffer_atr, atr_n, hold_bars):
    ind = indicators(df, buffer_atr, atr_n, hold_bars)

    hours = df.index.hour
    day = df.index.normalize()
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    asia_high = ind["asia_high"].values
    breakout_level = ind["breakout_level"].values
    hours_arr = hours.values
    day_codes = day.values

    entered_today = {}  # day -> bool, ya se entró una vez ese día
    in_position = False
    entry_idx = None
    entry_day = None

    for i in range(n):
        d = day_codes[i]

        # --- Gestión de salida si estamos en posición ---
        if in_position:
            bars_held = i - entry_idx
            level = asia_high[i]  # nivel del día de entrada (constante tras
            # cerrarse la sesión asiática de ese día)
            broke_back = (not np.isnan(level)) and (close[i] < level)
            time_exit = hours_arr[i] >= 20 and d == entry_day
            new_day = d != entry_day
            hold_exit = bars_held >= hold_bars

            if broke_back or time_exit or hold_exit or new_day:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_day = None
            # continua evaluando; no se puede volver a entrar en la misma barra

        # --- Evaluación de entrada (solo si no estamos en posición) ---
        if not in_position:
            window_ok = 7 <= hours_arr[i] <= 12
            already = entered_today.get(d, False)
            level = breakout_level[i]
            ah = asia_high[i]

            if (
                window_ok
                and not already
                and not np.isnan(level)
                and not np.isnan(ah)
                and close[i] > level
            ):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_day = d
                entered_today[d] = True

    return entries, exits