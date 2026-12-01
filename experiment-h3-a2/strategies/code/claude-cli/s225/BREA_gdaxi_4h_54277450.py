import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "exit_lookback": (3, 25, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, lookback, exit_lookback, hold_max):
    """
    Valores continuos intermedios de la estrategia:
      - entry_level: máximo de 'high' en las 'lookback' barras previas
        (excluye la barra actual mediante shift(1)).
      - exit_level: mínimo de 'low' en las 'exit_lookback' barras previas
        (excluye la barra actual mediante shift(1)).
    Ambos son canales de Donchian desplazados un periodo para no usar
    información de la barra en curso.
    """
    high = df["high"]
    low = df["low"]

    entry_level = high.rolling(window=lookback, min_periods=lookback).max().shift(1)
    exit_level = low.rolling(window=exit_lookback, min_periods=exit_lookback).min().shift(1)

    return pd.DataFrame(
        {
            "entry_level": entry_level,
            "exit_level": exit_level,
        },
        index=df.index,
    )


def generate_signals(df, lookback, exit_lookback, hold_max):
    """
    Entrada: close > max(high[t-lookback:t-1])  -> ruptura pura de N barras,
             sin ningún filtro de tendencia, volatilidad o continuación.
    Salida: close < min(low[t-exit_lookback:t-1])  (canal Donchian inferior)
            o han transcurrido 'hold_max' barras desde la entrada.

    Se simula el estado de la posición (dentro/fuera) con un bucle para
    poder contar correctamente las barras transcurridas desde la entrada
    y para no generar nuevas entradas mientras ya se está en posición.
    Solo se usan valores de la barra actual y anteriores (entry_level y
    exit_level ya vienen desplazados un periodo desde 'indicators').
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]

    entry_level = high.rolling(window=lookback, min_periods=lookback).max().shift(1)
    exit_level = low.rolling(window=exit_lookback, min_periods=exit_lookback).min().shift(1)

    close_vals = close.values
    entry_level_vals = entry_level.values
    exit_level_vals = exit_level.values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            lvl = entry_level_vals[i]
            if not np.isnan(lvl) and close_vals[i] > lvl:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            elvl = exit_level_vals[i]
            donchian_exit = (not np.isnan(elvl)) and (close_vals[i] < elvl)
            time_exit = bars_in_position >= hold_max
            if donchian_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits