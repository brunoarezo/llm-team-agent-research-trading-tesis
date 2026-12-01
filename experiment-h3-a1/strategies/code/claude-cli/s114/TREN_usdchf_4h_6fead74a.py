import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 40, "int"),
    "slow_ma": (20, 100, "int"),
    "slope_lag": (5, 30, "int"),
    "exit_n": (5, 30, "int"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, donchian_n, slow_ma, slope_lag, exit_n, max_hold):
    """
    Valores continuos intermedios de la estrategia:
      - upper_band: máximo de `donchian_n` barras previas (excluye la barra actual)
      - lower_band: mínimo de `exit_n` barras previas (excluye la barra actual)
      - slow_ma_val: media móvil simple de `slow_ma` barras del close
      - slow_ma_lag: slow_ma_val desplazada `slope_lag` barras hacia atrás
      - slope: slow_ma_val - slow_ma_lag (positivo => tendencia alcista)
    Todo calculado únicamente con información hasta la barra actual (t-1 para
    las bandas, que excluyen la barra en curso).
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Bandas de Donchian: se usa shift(1) para que la barra actual quede
    # excluida del cálculo (solo barras ya cerradas antes de ella).
    upper_band = high.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)
    lower_band = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    slow_ma_val = close.rolling(window=slow_ma, min_periods=slow_ma).mean()
    slow_ma_lag = slow_ma_val.shift(slope_lag)
    slope = slow_ma_val - slow_ma_lag

    out = pd.DataFrame(
        {
            "upper_band": upper_band,
            "lower_band": lower_band,
            "slow_ma_val": slow_ma_val,
            "slow_ma_lag": slow_ma_lag,
            "slope": slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, slow_ma, slope_lag, exit_n, max_hold):
    ind = indicators(df, donchian_n, slow_ma, slope_lag, exit_n, max_hold)

    close = df["close"]
    upper_band = ind["upper_band"]
    lower_band = ind["lower_band"]
    slope_positive = ind["slope"] > 0

    # Cruce de close por encima del máximo de N barras previas.
    above_upper = (close > upper_band).fillna(False)
    cross_up = above_upper & (~above_upper.shift(1).fillna(False))

    # Cruce de close por debajo del mínimo de exit_n barras previas.
    below_lower = (close < lower_band).fillna(False)
    cross_down = below_lower & (~below_lower.shift(1).fillna(False))

    raw_entry = (cross_up & slope_positive.fillna(False)).to_numpy()
    raw_exit = cross_down.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if raw_exit[i] or bars_since_entry >= max_hold:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits