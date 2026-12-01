import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (100, 300, "int"),
    "n_corto": (10, 40, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_largo, n_corto, k_banda, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()
    std_corto = close.rolling(n_corto).std()
    banda_inferior = sma_corto - k_banda * std_corto

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["std_corto"] = std_corto
    out["banda_inferior"] = banda_inferior
    return out


def generate_signals(df, n_largo, n_corto, k_banda, hold_max):
    close = df["close"]

    ind = indicators(df, n_largo, n_corto, k_banda, hold_max)
    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    banda_inferior = ind["banda_inferior"]

    # Estructura de apreciación intacta: cierre de la barra anterior por encima de su media larga.
    estructura_intacta_prev = close.shift(1) > sma_largo.shift(1)

    # Señal: cierre actual cae por debajo de la banda inferior, con estructura intacta.
    toque_banda = (close < banda_inferior) & estructura_intacta_prev

    # Confirmación: la barra siguiente cierra por encima del cierre de la barra de señal.
    confirmacion = close > close.shift(1)

    entries_raw = toque_banda.shift(1).fillna(False) & confirmacion

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    sma_corto_vals = sma_corto.values
    sma_largo_vals = sma_largo.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida = False

            if not np.isnan(sma_corto_vals[i]) and close_vals[i] > sma_corto_vals[i]:
                salida = True
            elif barras_en_posicion >= hold_max:
                salida = True
            elif not np.isnan(sma_largo_vals[i]) and close_vals[i] < sma_largo_vals[i]:
                salida = True

            if salida:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits