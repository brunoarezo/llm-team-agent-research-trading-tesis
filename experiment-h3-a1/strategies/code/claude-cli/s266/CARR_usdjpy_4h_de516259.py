import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (100, 400, "int"),
    "banda_n": (10, 60, "int"),
    "k_desv": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, tendencia_n, banda_n, k_desv, hold_max):
    close = df["close"]

    ma_tendencia = close.rolling(tendencia_n).mean()
    ma_banda = close.rolling(banda_n).mean()
    std_banda = close.rolling(banda_n).std()
    banda_inferior = ma_banda - k_desv * std_banda

    out = pd.DataFrame(index=df.index)
    out["ma_tendencia"] = ma_tendencia
    out["ma_banda"] = ma_banda
    out["std_banda"] = std_banda
    out["banda_inferior"] = banda_inferior
    return out


def generate_signals(df, tendencia_n, banda_n, k_desv, hold_max):
    close = df["close"]
    ind = indicators(df, tendencia_n, banda_n, k_desv, hold_max)

    # Tendencia estructural alcista intacta (barra cerrada por encima de la media larga)
    tendencia_alcista = (close > ind["ma_tendencia"]).fillna(False)

    # Retroceso: cierre por debajo de la banda inferior (media - k desviaciones)
    retroceso = (close < ind["banda_inferior"]).fillna(False)

    señal_entrada = (tendencia_alcista & retroceso).to_numpy()

    # Salida por reversión a la media de la banda
    vuelta_media = (close > ind["ma_banda"]).fillna(False).to_numpy()

    n = len(df)
    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    # Recorrido causal: en cada barra solo se usa información ya conocida
    # (señal de entrada/salida de esa misma barra o anteriores), nunca futura.
    for i in range(n):
        if not en_posicion:
            if señal_entrada[i]:
                en_posicion = True
                barras_en_posicion = 0
                entradas_arr[i] = True
        else:
            barras_en_posicion += 1
            if vuelta_media[i] or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)
    return entradas, salidas