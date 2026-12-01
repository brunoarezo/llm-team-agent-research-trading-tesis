import numpy as np
import pandas as pd

PARAM_SPACE = {
    "N": (20, 120, "int"),          # ventana de ruptura de máximos de cierre (barras de 4h)
    "sma_period": (100, 300, "int"),  # media móvil larga de tendencia
    "atr_period": (10, 40, "int"),    # ventana del ATR para el trailing stop
    "atr_mult": (1.0, 5.0, "float"),  # múltiplo de ATR para la distancia del trailing stop
}


def indicators(df, N, sma_period, atr_period, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo móvil de los cierres de las últimas N barras (incluye la barra actual, sin mirar al futuro)
    rolling_max_close = close.rolling(window=N, min_periods=N).max()

    # Media móvil simple larga como filtro de tendencia
    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()

    # True Range y ATR, ambos causales (usan solo el cierre anterior y el rango actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(
        {
            "rolling_max_close": rolling_max_close,
            "sma": sma,
            "tr": tr,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, sma_period, atr_period, atr_mult):
    ind = indicators(df, N, sma_period, atr_period, atr_mult)

    close = df["close"]
    rolling_max_close = ind["rolling_max_close"]
    sma = ind["sma"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_since_entry = -np.inf

    close_vals = close.values
    rmax_vals = rolling_max_close.values
    sma_vals = sma.values
    atr_vals = atr.values

    for i in range(n):
        c = close_vals[i]
        rmax = rmax_vals[i]
        s = sma_vals[i]
        a = atr_vals[i]

        if in_position:
            if c > highest_since_entry:
                highest_since_entry = c

            exit_cond = False

            if not np.isnan(a):
                trailing_stop = highest_since_entry - atr_mult * a
                if c < trailing_stop:
                    exit_cond = True

            if not np.isnan(s) and c < s:
                exit_cond = True

            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                highest_since_entry = -np.inf
        else:
            if not np.isnan(rmax) and not np.isnan(s):
                if c >= rmax and c > s:
                    entries.iloc[i] = True
                    in_position = True
                    highest_since_entry = c

    return entries, exits