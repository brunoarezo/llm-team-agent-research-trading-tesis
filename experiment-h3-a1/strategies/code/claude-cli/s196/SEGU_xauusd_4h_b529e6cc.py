import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),      # ventana de la media del rango (barras 4h)
    "k_exp": (1.2, 2.5, "float"),   # múltiplo de expansión de rango exigido
    "pos_close": (0.5, 0.9, "float"),  # posición mínima del cierre dentro del rango
    "ma_n": (20, 100, "int"),       # media móvil de régimen sobre el cierre
    "hold_max": (5, 60, "int"),     # barras máximas en posición
}


def indicators(df, n_rango, k_exp, pos_close, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_ma = rango.rolling(window=n_rango, min_periods=n_rango).mean()
    expansion_ratio = rango / rango_ma

    rango_seguro = rango.replace(0.0, np.nan)
    close_pos = (close - low) / rango_seguro

    ma_close = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_ma"] = rango_ma
    out["expansion_ratio"] = expansion_ratio
    out["close_pos"] = close_pos
    out["ma_close"] = ma_close
    return out


def generate_signals(df, n_rango, k_exp, pos_close, ma_n, hold_max):
    ind = indicators(df, n_rango, k_exp, pos_close, ma_n, hold_max)

    cond_expansion = ind["expansion_ratio"] > k_exp
    cond_cierre_extremo = ind["close_pos"] > pos_close
    cond_regimen = df["close"] > ind["ma_close"]

    setup = (cond_expansion & cond_cierre_extremo & cond_regimen).fillna(False).to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_low = np.nan
    bars_held = 0

    for i in range(1, n):
        if not in_position:
            # setup evaluado con datos cerrados de la barra i-1 -> entrada en apertura de barra i
            if setup[i - 1]:
                entries[i] = True
                in_position = True
                stop_low = low_arr[i - 1]  # mínimo de la barra de expansión (señal)
                bars_held = 0
        else:
            bars_held += 1
            invalidada = close_arr[i] < stop_low
            tiempo_agotado = bars_held >= hold_max
            if invalidada or tiempo_agotado:
                exits[i] = True
                in_position = False
                stop_low = np.nan
                bars_held = 0

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas