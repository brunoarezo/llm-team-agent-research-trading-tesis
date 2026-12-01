import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donch_n": (10, 60, "int"),
    "ma_n": (20, 100, "int"),
    "slope_n": (5, 40, "int"),
    "trail_n": (5, 40, "int"),
    "hold_max": (20, 150, "int"),
}


def indicators(df, donch_n, ma_n, slope_n, trail_n, hold_max):
    """
    Valores continuos intermedios de la estrategia.

    - donchian_high: máximo de las `donch_n` barras previas (excluye la barra
      actual, se calcula sobre close ya desplazado 1 periodo).
    - sma: media móvil simple de `ma_n` barras sobre el cierre.
    - sma_ref: valor de la sma hace `slope_n` barras (referencia de pendiente).
    - slope: sma - sma_ref (pendiente en unidades de precio).
    - trail_low: mínimo de las `trail_n` barras previas de low (excluye la
      barra actual, para el trailing de salida).

    `hold_max` no genera un indicador continuo propio (es un contador de
    barras desde la entrada, dependiente del estado de la posición), pero se
    declara aquí para mantener la firma idéntica a PARAM_SPACE.
    """
    close = df["close"]
    low = df["low"]

    donchian_high = close.shift(1).rolling(window=donch_n, min_periods=donch_n).max()

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sma_ref = sma.shift(slope_n)
    slope = sma - sma_ref

    trail_low = low.shift(1).rolling(window=trail_n, min_periods=trail_n).min()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "sma": sma,
            "sma_ref": sma_ref,
            "slope": slope,
            "trail_low": trail_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donch_n, ma_n, slope_n, trail_n, hold_max):
    """
    Entrada: cierre rompe el máximo de Donchian de `donch_n` barras previas
    Y la sma de `ma_n` barras tiene pendiente positiva frente a su valor de
    hace `slope_n` barras.

    Salida: cierre cae por debajo del mínimo de `trail_n` barras previas, o
    se cumplen `hold_max` barras desde la entrada (lo que ocurra primero).

    Ambas condiciones se evalúan solo con información de barras ya cerradas
    (todo desplazado con shift(1) antes de los rolling).
    """
    ind = indicators(df, donch_n, ma_n, slope_n, trail_n, hold_max)
    close = df["close"]

    donch_break = close > ind["donchian_high"]
    slope_up = ind["sma"] > ind["sma_ref"]
    raw_entry = (donch_break & slope_up).fillna(False)

    trail_exit = (close < ind["trail_low"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.to_numpy()
    trail_exit_vals = trail_exit.to_numpy()
    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if trail_exit_vals[i] or bars_in_trade >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_in_trade = 0

    entries[:] = entries_vals
    exits[:] = exits_vals

    return entries, exits