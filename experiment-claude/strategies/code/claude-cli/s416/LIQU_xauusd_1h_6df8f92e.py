import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_cierres": (2, 6, "int"),
    "mult_rango": (1.0, 3.0, "float"),
    "ventana_atr": (10, 150, "float"),
    "max_barras": (2, 30, "int"),
}


def indicators(df, n_cierres, mult_rango, ventana_atr, max_barras):
    ventana_atr_int = max(2, int(round(ventana_atr)))
    n_cierres_int = max(1, int(round(n_cierres)))

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)

    # Bajista estricta
    bajista = (close < open_).astype(float)

    # Conteo de cierres bajistas consecutivos (incluyendo la barra actual)
    bajista_count = bajista.copy()
    grupo = (bajista == 0).cumsum()
    bajista_count = bajista.groupby(grupo).cumsum()

    # Media del rango de las ventana_atr barras PREVIAS a la secuencia actual.
    # Se usa el rango medio desplazado una barra (shift(1)) para no incluir
    # la barra actual, y se calcula sobre una ventana móvil ya cerrada.
    rango_medio_prev = rango.shift(1).rolling(window=ventana_atr_int, min_periods=ventana_atr_int).mean()

    rango_actual = rango
    rango_expandido_ratio = rango_actual / rango_medio_prev

    # Posicion del cierre dentro de su propio rango (0 = cierre en el low, 1 = cierre en el high)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_cierre = (close - low) / rango
    pos_cierre = pos_cierre.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["bajista"] = bajista
    out["bajista_count"] = bajista_count
    out["rango_medio_prev"] = rango_medio_prev
    out["rango_expandido_ratio"] = rango_expandido_ratio
    out["pos_cierre"] = pos_cierre
    out["n_cierres_usado"] = n_cierres_int
    out["mult_rango"] = mult_rango
    out["ventana_atr_usado"] = ventana_atr_int
    out["max_barras_usado"] = max_barras

    return out


def generate_signals(df, n_cierres, mult_rango, ventana_atr, max_barras):
    ind = indicators(df, n_cierres, mult_rango, ventana_atr, max_barras)

    n_cierres_int = max(1, int(round(n_cierres)))
    max_barras_int = max(1, int(round(max_barras)))

    high = df["high"]
    close = df["close"]

    condicion_secuencia = ind["bajista_count"] >= n_cierres_int
    condicion_rango = ind["rango_expandido_ratio"] > mult_rango
    condicion_pos_cierre = ind["pos_cierre"] < 0.33

    senal_bruta = condicion_secuencia & condicion_rango & condicion_pos_cierre
    senal_bruta = senal_bruta.fillna(False)

    # Entrada en la apertura de la siguiente barra: la señal evaluada sobre
    # barras cerradas se desplaza una posición hacia adelante.
    entries = senal_bruta.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        # high de la barra de entrada (la propia barra donde se abrió la posicion)
        high_entrada = high_arr[i]
        limite = min(n - 1, i + max_barras_int)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if close_arr[j] > high_entrada:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits