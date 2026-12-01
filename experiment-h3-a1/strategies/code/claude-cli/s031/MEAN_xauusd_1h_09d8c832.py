import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (20, 90, "int"),          # barras de lookback para el mínimo/máximo del rango previo
    "atr_period": (10, 50, "int"), # periodo del ATR usado para medir el rango de la barra
    "atr_mult": (0.5, 3.0, "float"),  # múltiplo de ATR que exige la barra de barrido
    "M": (10, 60, "int"),          # barras máximas que se mantiene la posición
}


def indicators(df, N, atr_period, atr_mult, M):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range y ATR, calculados solo con datos hasta la barra actual
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    # Mínimo/máximo de las N barras previas, excluyendo la barra actual (sin lookahead)
    range_low = low.shift(1).rolling(N).min()
    range_high = high.shift(1).rolling(N).max()

    bar_range = high - low
    atr_threshold = atr.shift(1) * atr_mult  # umbral con el ATR ya cerrado, previo a esta barra

    out = pd.DataFrame(
        {
            "range_low": range_low,
            "range_high": range_high,
            "atr": atr,
            "bar_range": bar_range,
            "atr_threshold": atr_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, atr_period, atr_mult, M):
    ind = indicators(df, N, atr_period, atr_mult, M)

    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    range_low = ind["range_low"].to_numpy()
    range_high = ind["range_high"].to_numpy()
    bar_range = ind["bar_range"].to_numpy()
    atr_threshold = ind["atr_threshold"].to_numpy()

    # Condición de entrada: barrido del mínimo, recuperación por encima y rango amplio (cascada)
    raw_entry = (
        (low < range_low)
        & (close > range_low)
        & (bar_range > atr_threshold)
    )
    raw_entry = np.where(np.isnan(range_low) | np.isnan(atr_threshold), False, raw_entry)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    target = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_low = low[i]
                target = range_high[i]
                bars_held = 0
                # no se evalúa salida en la misma barra de entrada
                continue
        else:
            bars_held += 1
            hit_target = (not np.isnan(target)) and close[i] >= target
            hit_invalidation = close[i] < entry_low
            hit_timeout = bars_held >= M
            if hit_target or hit_invalidation or hit_timeout:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits