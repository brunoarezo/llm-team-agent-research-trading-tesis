import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_low": (5, 40, "int"),      # ventana del canal corto (mínimo de cierres previos)
    "n_trend": (50, 250, "int"),  # media larga que filtra régimen alcista
    "n_fast": (5, 50, "int"),     # media rápida usada como salida por recuperación
    "hold_max": (5, 60, "int"),   # barras máximas en posición si no se recupera la media
}


def indicators(df, n_low, n_trend, n_fast, hold_max):
    close = df["close"]

    # Mínimo de las n_low barras CERRADAS previas, excluyendo la barra actual.
    rolling_low = close.shift(1).rolling(window=n_low, min_periods=n_low).min()

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()
    sma_fast = close.rolling(window=n_fast, min_periods=n_fast).mean()

    out = pd.DataFrame(
        {
            "rolling_low": rolling_low,
            "sma_trend": sma_trend,
            "sma_fast": sma_fast,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_low, n_trend, n_fast, hold_max):
    ind = indicators(df, n_low, n_trend, n_fast, hold_max)

    close = df["close"].to_numpy(copy=True)
    rolling_low = ind["rolling_low"].to_numpy(copy=True)
    sma_trend = ind["sma_trend"].to_numpy(copy=True)
    sma_fast = ind["sma_fast"].to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = ~(np.isnan(rolling_low) | np.isnan(sma_trend) | np.isnan(sma_fast))

    entry_condition = valid & (close < rolling_low) & (close > sma_trend)
    exit_condition_recovery = valid & (close > sma_fast)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_condition_recovery[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s