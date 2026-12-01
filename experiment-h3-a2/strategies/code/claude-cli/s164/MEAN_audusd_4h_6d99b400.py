import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 40, "int"),          # media móvil corta: filtro de entrada y disparador de salida
    "n_long_ma": (100, 300, "int"),   # media móvil larga: filtro estructural (no comprar en colapso)
    "n_atr": (7, 30, "int"),          # ventana para el ATR de referencia
    "k": (0.8, 2.5, "float"),         # múltiplo de ATR que define "rango sobreextendido"
    "hold_max": (3, 20, "int"),       # barras máximas en posición antes de forzar salida
}


def indicators(df, n_ma, n_long_ma, n_atr, k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range clásico, solo con datos hasta la barra actual (incluida)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(window=n_atr, min_periods=n_atr).mean()
    # Baseline de ATR excluyendo la barra actual, para no inflar el umbral con
    # la propia barra extrema que se está evaluando.
    atr_baseline = atr.shift(1)

    rng = high - low
    # Posición del cierre dentro del rango de la barra: 0 = cierre en el low,
    # 1 = cierre en el high. NaN si el rango es cero (barra sin movimiento).
    close_pos = (close - low) / rng.replace(0, np.nan)

    ma_n = close.rolling(window=n_ma, min_periods=n_ma).mean()
    ma_long = close.rolling(window=n_long_ma, min_periods=n_long_ma).mean()

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "atr_baseline": atr_baseline,
            "range": rng,
            "close_pos": close_pos,
            "ma_n": ma_n,
            "ma_long": ma_long,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, n_long_ma, n_atr, k, hold_max):
    ind = indicators(df, n_ma, n_long_ma, n_atr, k, hold_max)

    close = df["close"]

    rng = ind["range"]
    atr_baseline = ind["atr_baseline"]
    close_pos = ind["close_pos"]
    ma_n = ind["ma_n"]
    ma_long = ind["ma_long"]

    # Condición de entrada, evaluada solo con la barra ya cerrada:
    #  - cierre en el cuartil inferior del rango de la propia barra
    #  - rango de la barra muy por encima del ATR "reciente" (baseline previo)
    #  - precio por debajo de la media corta (sobreextensión bajista)
    #  - precio por encima de la media larga (no comprar en colapso estructural)
    raw_entry = (
        (close_pos < 0.25)
        & (rng > k * atr_baseline)
        & (close < ma_n)
        & (close > ma_long)
    )
    raw_entry = raw_entry.fillna(False)

    # Señal de salida por recuperación: cierre vuelve por encima de la media corta
    exit_ma = (close > ma_n).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_ma.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits