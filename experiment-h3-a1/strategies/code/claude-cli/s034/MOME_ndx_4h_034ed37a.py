import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (20, 120, "int"),
    "n_corto": (5, 40, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df, n_largo, n_corto, hold_max):
    close = df["close"]

    mom_largo = close - close.shift(n_largo)
    mom_corto = close - close.shift(n_corto)

    out = pd.DataFrame(index=df.index)
    out["mom_largo"] = mom_largo
    out["mom_corto"] = mom_corto
    return out


def generate_signals(df, n_largo, n_corto, hold_max):
    close = df["close"]

    close_largo = close.shift(n_largo)
    close_corto = close.shift(n_corto)

    cond_entrada = (close > close_largo) & (close > close_corto)
    cond_salida_mom = close < close_corto

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cond_entrada_arr = cond_entrada.to_numpy()
    cond_salida_arr = cond_salida_mom.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if cond_entrada_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if cond_salida_arr[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits