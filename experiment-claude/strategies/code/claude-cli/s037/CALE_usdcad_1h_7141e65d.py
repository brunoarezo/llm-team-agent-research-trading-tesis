import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes (convención pandas dayofweek)
    "hora_entrada": (0, 23, "int"),    # hora del día (según índice horario del df)
    "n_ma": (10, 80, "int"),           # periodo de la media móvil de contexto
    "hold_bars": (5, 80, "int"),       # barras máximas en la posición
    "k": (0.5, 4.0, "float"),          # múltiplo de ATR(14) para el stop
}


def indicators(df, dia_entrada, hora_entrada, n_ma, hold_bars, k):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Media móvil de contexto: solo usa barras ya cerradas hasta la actual (trailing)
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    # ATR(14) clásico, con verdadero rango basado únicamente en datos pasados/actuales
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=14, min_periods=14).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "dayofweek": dow,
            "hour": hour,
            "close_above_ma": (close > ma).astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_ma, hold_bars, k):
    close = df["close"]
    ind = indicators(df, dia_entrada, hora_entrada, n_ma, hold_bars, k)
    ma = ind["ma"]
    atr = ind["atr"]
    dow = ind["dayofweek"]
    hour = ind["hour"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condición base de disparo (sin mirar hacia adelante): día/hora correctos
    # y cierre por encima de la media móvil de contexto (barra cerrada actual).
    trigger = (dow == dia_entrada) & (hour == hora_entrada) & (close > ma) & ma.notna() & atr.notna()

    in_position = False
    entry_close = np.nan
    bars_in_trade = 0

    close_vals = close.values
    atr_vals = atr.values
    trigger_vals = trigger.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if trigger_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_close = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            stop_level = entry_close - k * atr_vals[i] if not np.isnan(atr_vals[i]) else -np.inf
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_close = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits