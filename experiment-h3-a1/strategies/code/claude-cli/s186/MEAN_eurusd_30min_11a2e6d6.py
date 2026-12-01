import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),          # nº de barras para minimo previo, ATR y SMA
    "r": (1.0, 3.0, "float"),     # múltiplo de ATR que debe superar el rango de la barra de barrido
    "hold_max": (3, 40, "int"),   # nº máximo de barras en la operación
    "stop_atr": (0.2, 3.0, "float"),  # múltiplo de ATR para el stop bajo el mínimo de entrada
}


def indicators(df, n, r, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Mínimo de las n barras ANTERIORES a la actual (no incluye la barra actual).
    L = low.shift(1).rolling(window=n, min_periods=n).min()

    # True range clásico, y ATR calculado sobre las n barras previas (excluye la actual).
    prev_close = close.shift(1)
    tr0 = high - low
    tr1 = (high - prev_close).abs()
    tr2 = (low - prev_close).abs()
    tr = pd.concat([tr0, tr1, tr2], axis=1).max(axis=1)
    atr_prev = tr.shift(1).rolling(window=n, min_periods=n).mean()

    # Media móvil simple de n barras (incluye el cierre actual, dato ya conocido en ese cierre).
    sma_n = close.rolling(window=n, min_periods=n).mean()

    bar_range = high - low
    threshold = r * atr_prev
    generic_stop_level = low - stop_atr * atr_prev

    out = pd.DataFrame(
        {
            "L": L,
            "tr": tr,
            "atr_prev": atr_prev,
            "sma_n": sma_n,
            "bar_range": bar_range,
            "threshold": threshold,
            "generic_stop_level": generic_stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, r, hold_max, stop_atr):
    ind = indicators(df, n, r, hold_max, stop_atr)

    low = df["low"]
    close = df["close"]

    L = ind["L"]
    atr_prev = ind["atr_prev"]
    sma_n = ind["sma_n"]
    bar_range = ind["bar_range"]

    # Condiciones de barrido evaluadas al cierre de la barra actual (todo dato conocido en ese cierre).
    raw_signal = (low < L) & (close > L) & (bar_range > r * atr_prev)
    raw_signal = raw_signal.fillna(False)

    # La entrada real ocurre en la apertura de la barra SIGUIENTE a la señal.
    entries_signal = raw_signal.shift(1).fillna(False).astype(bool)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_stop_level = np.nan

    low_vals = low.to_numpy()
    close_vals = close.to_numpy()
    sma_vals = sma_n.to_numpy()
    atr_vals = atr_prev.to_numpy()
    signal_vals = entries_signal.to_numpy()

    for i in range(n_bars):
        if not in_position:
            if signal_vals[i]:
                in_position = True
                entry_idx = i
                entries.iloc[i] = True
                atr_at_entry = atr_vals[i]
                if np.isnan(atr_at_entry):
                    atr_at_entry = 0.0
                entry_stop_level = low_vals[i] - stop_atr * atr_at_entry
        else:
            bars_held = i - entry_idx
            if bars_held <= 0:
                continue  # no se evalúa salida en la propia barra de entrada

            c = close_vals[i]
            sma_i = sma_vals[i]

            hit_stop = c < entry_stop_level
            hit_target = (not np.isnan(sma_i)) and (c > sma_i)
            hit_time = bars_held >= hold_max

            if hit_stop or hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_stop_level = np.nan

    return entries, exits