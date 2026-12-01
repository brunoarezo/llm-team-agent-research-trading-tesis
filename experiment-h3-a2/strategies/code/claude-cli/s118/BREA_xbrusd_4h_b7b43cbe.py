import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (5, 30, "int"),
    "rango_largo": (40, 150, "int"),
    "ratio_comp": (0.2, 0.7, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, rango_n, rango_largo, ratio_comp, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    max_n = high.rolling(rango_n).max()
    min_n = low.rolling(rango_n).min()
    rango_corto = max_n - min_n

    max_largo = high.rolling(rango_largo).max()
    min_largo = low.rolling(rango_largo).min()
    rango_largo_val = max_largo - min_largo

    # Máximo y mínimo de las rango_n barras ANTERIORES a la actual (no incluye la barra actual)
    max_n_prev = max_n.shift(1)
    min_n_prev = min_n.shift(1)
    rango_corto_prev = rango_corto.shift(1)
    rango_largo_prev = rango_largo_val.shift(1)

    ratio_amplitud = rango_corto_prev / rango_largo_prev.replace(0, np.nan)
    consolidacion = ratio_amplitud < ratio_comp
    ruptura_alcista = close > max_n_prev

    out = pd.DataFrame(index=df.index)
    out["max_n_prev"] = max_n_prev
    out["min_n_prev"] = min_n_prev
    out["rango_corto_prev"] = rango_corto_prev
    out["rango_largo_prev"] = rango_largo_prev
    out["ratio_amplitud"] = ratio_amplitud
    out["consolidacion"] = consolidacion.astype(float)
    out["ruptura_alcista"] = ruptura_alcista.astype(float)
    return out


def generate_signals(df, rango_n, rango_largo, ratio_comp, hold_max):
    ind = indicators(df, rango_n, rango_largo, ratio_comp, hold_max)

    setup = (ind["consolidacion"] > 0) & (ind["ruptura_alcista"] > 0)
    # Entrada en la apertura de la barra siguiente -> señal desplazada un paso adelante
    entries = setup.shift(1).fillna(False).astype(bool)

    # Nivel de stop: mínimo de las rango_n barras usadas en la ruptura.
    # Ese nivel se fija en la barra de la señal (setup) y se mantiene mientras dura la operación.
    stop_level = ind["min_n_prev"].where(setup)
    stop_level = stop_level.shift(1)
    stop_level = stop_level.ffill()

    close = df["close"]
    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    stop_arr = stop_level.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_trade = 0
    current_stop = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = (not np.isnan(current_stop)) and (close_arr[i] < current_stop)
            hit_time = bars_in_trade >= hold_max
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                current_stop = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            current_stop = stop_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits