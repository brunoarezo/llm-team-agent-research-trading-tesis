import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 220, "int"),
    "k_entrada": (0.5, 3.5, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, ventana, k_entrada, hold_max):
    close = df["close"]

    med = close.rolling(ventana).median()
    abs_dev = (close - med).abs()
    mad = abs_dev.rolling(ventana).median()

    # Evitar división por cero cuando la dispersión es nula
    mad_safe = mad.replace(0.0, np.nan)
    d = (close - med) / mad_safe

    out = pd.DataFrame(index=df.index)
    out["med"] = med
    out["mad"] = mad
    out["d"] = d
    return out


def generate_signals(df, ventana, k_entrada, hold_max):
    close = df["close"]

    ind = indicators(df, ventana, k_entrada, hold_max)
    med = ind["med"]
    d = ind["d"]

    # Todo con datos cerrados y desplazados una barra: nada de la barra actual
    med_prev = med.shift(1)
    d_prev = d.shift(1)

    close_t1 = close.shift(1)
    close_t2 = close.shift(2)

    sobreventa = d_prev < -k_entrada
    impulso_agotado = close_t1 >= close_t2

    entries = (sobreventa & impulso_agotado).fillna(False)

    # Salida: el cierre (ya cerrado, de la barra previa) recupera la mediana
    exit_reversion = (close_t1 >= med_prev).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_reversion_arr = exit_reversion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_reversion_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits