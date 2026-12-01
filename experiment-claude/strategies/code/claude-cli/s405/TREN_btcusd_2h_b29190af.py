import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (60, 260, "int"),
    "ventana_corta": (8, 40, "int"),
    "pendiente_bars": (5, 50, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "hold_max": (8, 48, "int"),
}


def indicators(df, ventana_larga, ventana_corta, pendiente_bars, k_banda, hold_max):
    close = df["close"]

    ma_larga = close.rolling(ventana_larga).mean()
    ma_corta = close.rolling(ventana_corta).mean()

    ma_larga_pasada = ma_larga.shift(pendiente_bars)
    tendencia_subiendo = ma_larga > ma_larga_pasada
    precio_sobre_larga = close > ma_larga
    tendencia_valida = tendencia_subiendo & precio_sobre_larga

    retornos = close.pct_change()
    std_corta = retornos.rolling(ventana_corta).std()
    banda_inferior = ma_corta - k_banda * std_corta * ma_corta

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_corta"] = ma_corta
    out["ma_larga_pasada"] = ma_larga_pasada
    out["tendencia_valida"] = tendencia_valida
    out["std_corta"] = std_corta
    out["banda_inferior"] = banda_inferior
    out["distancia_banda"] = close - banda_inferior
    return out


def generate_signals(df, ventana_larga, ventana_corta, pendiente_bars, k_banda, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_larga, ventana_corta, pendiente_bars, k_banda, hold_max)

    ma_larga = ind["ma_larga"]
    ma_corta = ind["ma_corta"]
    tendencia_valida = ind["tendencia_valida"]
    banda_inferior = ind["banda_inferior"]

    toque_banda = close < banda_inferior

    condicion_entrada = (tendencia_valida & toque_banda).fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_entrada_arr = condicion_entrada.to_numpy()
    close_arr = close.to_numpy()
    ma_corta_arr = ma_corta.to_numpy()
    ma_larga_arr = ma_larga.to_numpy()

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if cond_entrada_arr[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            precio = close_arr[i]
            mc = ma_corta_arr[i]
            ml = ma_larga_arr[i]

            salir = False
            if not np.isnan(mc) and precio > mc:
                salir = True
            if not np.isnan(ml) and precio < ml:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True

            if salir:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas