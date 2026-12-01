import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tick_lookback": (10, 40, "int"),
    "trend_window": (100, 300, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_window": (7, 28, "int"),
}


def indicators(df, tick_lookback, trend_window, hold_bars, stop_atr, atr_window):
    out = pd.DataFrame(index=df.index)

    # Mediana móvil del volumen de tics (usamos "volume" como proxy de tics),
    # calculada solo con barras ya cerradas.
    vol_median = df["volume"].rolling(tick_lookback, min_periods=tick_lookback).median()
    out["vol_median"] = vol_median
    out["volume"] = df["volume"]

    # Día natural para detectar la última barra "de actividad alta" de cada día.
    day = df.index.normalize()
    out["day"] = day

    # Marca de "barra de cierre del contado": volumen por encima de su mediana móvil.
    high_activity = df["volume"] > vol_median
    out["high_activity"] = high_activity.astype(float)

    # Última barra del día con alta actividad = última ocurrencia True dentro de cada día.
    # Se calcula sin mirar al futuro: es la última barra True vista hasta el momento,
    # comparada contra si es la última del día (eso se resuelve en generate_signals
    # comparando con el día siguiente, información ya disponible al cierre del día).
    out["close"] = df["close"]

    # Estructura de largo plazo.
    sma_trend = df["close"].rolling(trend_window, min_periods=trend_window).mean()
    out["sma_trend"] = sma_trend
    out["uptrend"] = (df["close"] > sma_trend).astype(float)

    # ATR de N barras (True Range clásico, sin adelantar información).
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()
    out["atr"] = atr

    out["hold_bars_param"] = float(hold_bars)
    out["stop_atr_param"] = float(stop_atr)

    return out


def generate_signals(df, tick_lookback, trend_window, hold_bars, stop_atr, atr_window):
    ind = indicators(df, tick_lookback, trend_window, hold_bars, stop_atr, atr_window)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day = ind["day"].values
    high_activity = ind["high_activity"].values.astype(bool)
    uptrend = ind["uptrend"].values.astype(bool)
    close = df["close"].values
    low = df["low"].values
    atr = ind["atr"].values

    valid = ~np.isnan(ind["vol_median"].values) & ~np.isnan(ind["sma_trend"].values) & ~np.isnan(atr)

    # Detectar, para cada barra i, si es la ÚLTIMA barra de su día con actividad alta.
    # Esto solo puede confirmarse al cerrar la barra siguiente perteneciente a otro día
    # (o al llegar al final de la serie), por lo que la señal de entrada se marca en la
    # barra i pero solo puede "confirmarse" cuando ya sabemos que no hay otra barra de
    # alta actividad después dentro del mismo día. Para no usar información futura,
    # usamos el cambio de día detectado en la barra siguiente (ya cerrada) como
    # confirmación retrospectiva de la última barra del día ANTERIOR: la entrada se
    # ejecuta entonces en la barra siguiente (apertura tras confirmar el cierre),
    # que es información ya disponible.
    #
    # Implementación: recorremos y mantenemos el índice de la última barra de alta
    # actividad vista en el día actual. Cuando detectamos (en la barra i, ya cerrada)
    # que el día cambió respecto a i-1, confirmamos que esa última barra de alta
    # actividad del día anterior fue definitiva, y dejamos la señal de entrada en la
    # barra i (barra siguiente, ya con toda la información pasada disponible).
    last_high_activity_idx = -1
    pending_entry_idx = -1

    for i in range(n):
        if i > 0 and day[i] != day[i - 1]:
            # Cambio de día confirmado: si el día anterior tuvo una barra de alta
            # actividad, esa era su cierre. Señal de entrada en la barra actual (i),
            # que ya está disponible y cerrada al momento de evaluar.
            if last_high_activity_idx != -1 and valid[last_high_activity_idx] and uptrend[last_high_activity_idx]:
                pending_entry_idx = i
            last_high_activity_idx = -1

        if valid[i] and high_activity[i]:
            last_high_activity_idx = i

        if pending_entry_idx == i:
            entries.iloc[i] = True
            pending_entry_idx = -1

    entry_indices = np.where(entries.values)[0]

    for entry_i in entry_indices:
        entry_low = low[entry_i]
        entry_atr = atr[entry_i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_low - stop_atr * entry_atr

        exit_i = None
        limit = min(entry_i + hold_bars, n - 1)
        for j in range(entry_i + 1, limit + 1):
            if close[j] < stop_level:
                exit_i = j
                break
        if exit_i is None:
            exit_i = limit

        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits