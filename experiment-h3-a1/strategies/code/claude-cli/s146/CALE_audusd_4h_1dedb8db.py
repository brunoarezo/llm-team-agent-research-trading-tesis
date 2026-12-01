import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_ent": (0, 4, "int"),   # dia de la semana de entrada (0=lunes ... 4=viernes)
    "d_sal": (0, 4, "int"),   # dia de la semana de salida (0=lunes ... 4=viernes)
    "M": (10, 100, "int"),    # periodo de la media movil de filtro de tendencia
    "H": (5, 60, "int"),      # numero maximo de barras 4h en la posicion
}


def indicators(df, d_ent, d_sal, M, H):
    close = df["close"]

    # Media movil simple de M barras (solo pasado, sin centrar)
    sma_m = close.rolling(window=M, min_periods=M).mean()

    # Dia de la semana de cada marca temporal (0=lunes ... 6=domingo)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Primera barra de cada dia calendario: compara con la barra anterior (pasado)
    new_day = (dow != dow.shift(1))
    new_day.iloc[0] = True

    # Marcas continuas/intermedias que definen las señales de dia de la semana
    entry_day_flag = ((dow == d_ent) & new_day).astype(int)
    exit_day_flag = ((dow == d_sal) & new_day).astype(int)
    trend_ok = (close > sma_m).astype(int)

    out = pd.DataFrame(
        {
            "sma_m": sma_m,
            "dow": dow,
            "entry_day_flag": entry_day_flag,
            "exit_day_flag": exit_day_flag,
            "trend_ok": trend_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, d_ent, d_sal, M, H):
    close = df["close"]

    sma_m = close.rolling(window=M, min_periods=M).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    new_day = (dow != dow.shift(1))
    new_day.iloc[0] = True

    entry_day = (dow == d_ent) & new_day
    exit_day = (dow == d_sal) & new_day
    trend_ok = close > sma_m

    entry_day_arr = entry_day.to_numpy()
    exit_day_arr = exit_day.to_numpy()
    trend_ok_arr = trend_ok.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    # Recorrido causal: en cada barra solo se usa informacion de esa barra
    # y de barras anteriores (sma con ventana pasada, dow.shift(1) hacia atras).
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_day_arr[i] or bars_held >= H:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_day_arr[i] and trend_ok_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits