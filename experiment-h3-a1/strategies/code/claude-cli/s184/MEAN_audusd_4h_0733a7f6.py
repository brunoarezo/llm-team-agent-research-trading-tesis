import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k_desv": (1.0, 3.0, "float"),
    "ultimas_cierres": (2, 5, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n, k_desv, ultimas_cierres, hold_max):
    close = df["close"]
    returns = close.pct_change()

    media_movil = close.rolling(n, min_periods=n).mean()
    desv_tipica = returns.rolling(n, min_periods=n).std()

    banda_inferior = media_movil - k_desv * desv_tipica * close

    # Secuencia de barras a la baja consecutivas (presión vendedora)
    baja = (close < close.shift(1)).astype(float)
    racha_bajista = baja.rolling(ultimas_cierres, min_periods=ultimas_cierres).sum()

    desviacion = (close - media_movil) / (desv_tipica * close)

    out = pd.DataFrame(index=df.index)
    out["media_movil"] = media_movil
    out["desv_tipica"] = desv_tipica
    out["banda_inferior"] = banda_inferior
    out["racha_bajista"] = racha_bajista
    out["desviacion"] = desviacion
    return out


def generate_signals(df, n, k_desv, ultimas_cierres, hold_max):
    close = df["close"]
    ind = indicators(df, n, k_desv, ultimas_cierres, hold_max)

    media_movil = ind["media_movil"]
    banda_inferior = ind["banda_inferior"]
    racha_bajista = ind["racha_bajista"]

    condicion_banda = close < banda_inferior
    condicion_racha = racha_bajista >= ultimas_cierres

    entradas_crudas = (condicion_banda & condicion_racha).fillna(False)

    n_barras = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_crudas.to_numpy()
    close_arr = close.to_numpy()
    media_arr = media_movil.to_numpy()

    entradas_out = np.zeros(n_barras, dtype=bool)
    salidas_out = np.zeros(n_barras, dtype=bool)

    for i in range(n_barras):
        if not en_posicion:
            if entradas_arr[i]:
                entradas_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            cruce_arriba = (
                not np.isnan(close_arr[i])
                and not np.isnan(media_arr[i])
                and close_arr[i] > media_arr[i]
            )
            if cruce_arriba or barras_en_posicion >= hold_max:
                salidas_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_out, index=df.index)
    salidas = pd.Series(salidas_out, index=df.index)

    return entradas, salidas