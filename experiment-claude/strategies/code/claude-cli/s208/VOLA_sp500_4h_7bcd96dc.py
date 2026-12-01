import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exp_mult": (1.2, 3.0, "float"),   # múltiplo del ATR previo que define "expansión" de rango
    "atr_n": (5, 30, "int"),           # nº de barras cerradas para el ATR de referencia
    "ma_n": (50, 300, "int"),          # media móvil larga que define estructura alcista intacta
    "hold_max": (3, 30, "int"),        # nº máximo de barras en posición antes de salida forzada
}


def indicators(df, exp_mult, atr_n, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)

    # Rango verdadero de la barra actual (solo usa datos hasta t, no futuros)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con atr_n barras CERRADAS ANTERIORES: se desplaza una barra
    # para que el ATR de la barra t no incluya el TR de la propia barra t.
    atr_prev = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    # Media móvil larga (usa barras cerradas hasta t inclusive, dato ya conocido al cierre)
    ma_long = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # Ratio de expansión: cuánto excede el TR actual al ATR previo
    range_ratio = tr / atr_prev

    is_down_bar = close < open_
    above_ma = close > ma_long

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_prev": atr_prev,
            "ma_long": ma_long,
            "range_ratio": range_ratio,
            "is_down_bar": is_down_bar.astype(float),
            "above_ma": above_ma.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, exp_mult, atr_n, ma_n, hold_max):
    ind = indicators(df, exp_mult, atr_n, ma_n, hold_max)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    range_ratio = ind["range_ratio"].to_numpy()
    is_down_bar = ind["is_down_bar"].to_numpy() > 0.5
    above_ma = ind["above_ma"].to_numpy() > 0.5

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Condición de entrada bruta (sin considerar aún si hay posición abierta):
    # expansión de rango a la baja con estructura larga intacta.
    raw_entry = (
        np.isfinite(range_ratio)
        & (range_ratio > exp_mult)
        & is_down_bar
        & above_ma
    )

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1
            if close[t] > entry_high or bars_held >= hold_max:
                exits[t] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
            # mientras esté en posición no se evalúan nuevas entradas
            continue

        if raw_entry[t]:
            entries[t] = True
            in_position = True
            entry_high = high[t]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits