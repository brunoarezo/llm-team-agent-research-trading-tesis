import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "k_exp": (1.3, 3.0, "float"),
    "pos_cierre": (0.55, 0.9, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_rango, k_exp, pos_cierre, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    rango_medio_prev = rango.shift(1).rolling(n_rango, min_periods=n_rango).mean()

    ratio_expansion = rango / rango_medio_prev
    retorno_barra = close - open_

    rango_seguro = rango.replace(0.0, np.nan)
    posicion_cierre = (close - low) / rango_seguro

    condicion_expansion = ratio_expansion > k_exp
    condicion_bajista = retorno_barra < 0
    condicion_absorcion = posicion_cierre > pos_cierre

    señal_bruta = condicion_expansion & condicion_bajista & condicion_absorcion

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio_prev"] = rango_medio_prev
    out["ratio_expansion"] = ratio_expansion
    out["retorno_barra"] = retorno_barra
    out["posicion_cierre"] = posicion_cierre
    out["señal_bruta"] = señal_bruta.astype(float)

    return out


def generate_signals(df, n_rango, k_exp, pos_cierre, hold_max):
    ind = indicators(df, n_rango, k_exp, pos_cierre, hold_max)

    señal_bruta = ind["señal_bruta"].fillna(0).astype(bool)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    idx_entrada = None
    max_señal = np.nan
    min_señal = np.nan

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    señal_vals = señal_bruta.values

    for i in range(n):
        if not en_posicion:
            if señal_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                idx_entrada = i
                max_señal = high_vals[i]
                min_señal = low_vals[i]
        else:
            barras_transcurridas = i - idx_entrada
            condicion_objetivo = close_vals[i] > max_señal
            condicion_stop = close_vals[i] < min_señal
            condicion_tiempo = barras_transcurridas >= hold_max

            if condicion_objetivo or condicion_stop or condicion_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
                idx_entrada = None
                max_señal = np.nan
                min_señal = np.nan

    return entradas, salidas