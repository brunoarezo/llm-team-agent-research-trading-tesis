import pandas as pd
import numpy as np

# Hora fija (hora local del índice de datos) del primer tramo de la sesión de
# contado siguiente. No es un parámetro libre: es una constante estructural
# del mercado (apertura del Xetra), igual que el resto de la lógica de sesión.
HORA_APERTURA = 9

PARAM_SPACE = {
    "ret_n": (3, 15, "int"),
    "rango_mult": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "hora_cierre": (12, 20, "int"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, ret_n, rango_mult, atr_n, hora_cierre, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True range y ATR: solo usan la barra actual y el cierre anterior,
    # nada de información futura.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # ATR medio de las ret_n barras YA CERRADAS anteriores a la barra actual:
    # se desplaza el ATR una posición antes de promediar la ventana, de modo
    # que en la fila t solo entran valores calculados hasta t-1.
    atr_medio = atr.shift(1).rolling(window=ret_n, min_periods=ret_n).mean()

    # Retorno acumulado de las ret_n barras cerradas anteriores a la actual
    # (desde el cierre en t-1-ret_n hasta el cierre en t-1).
    ret_ventana = close.shift(1) / close.shift(1 + ret_n) - 1.0

    # Rango (máximo-mínimo) de esas mismas ret_n barras cerradas anteriores.
    rango_ventana = (
        high.shift(1).rolling(window=ret_n, min_periods=ret_n).max()
        - low.shift(1).rolling(window=ret_n, min_periods=ret_n).min()
    )

    # Hora del propio timestamp de cada barra: es un dato disponible en el
    # instante en que la barra cierra (no depende de barras futuras), se usa
    # solo para localizar la barra de cierre de sesión / apertura de sesión.
    hora = pd.Series(df.index.hour, index=df.index).astype(float)
    es_cierre = (hora == float(hora_cierre)).astype(float)
    es_apertura = (hora == float(HORA_APERTURA)).astype(float)

    out = pd.DataFrame(
        {
            "ret_ventana": ret_ventana,
            "rango_ventana": rango_ventana,
            "atr": atr,
            "atr_medio": atr_medio,
            "umbral_rango": rango_mult * atr_medio,
            "es_cierre": es_cierre,
            "es_apertura": es_apertura,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_n, rango_mult, atr_n, hora_cierre, hold_max):
    ind = indicators(df, ret_n, rango_mult, atr_n, hora_cierre, hold_max)

    filtro_debilidad = (ind["ret_ventana"] < 0) & (
        ind["rango_ventana"] <= ind["umbral_rango"]
    )
    candidata_entrada = (ind["es_cierre"] > 0.5) & filtro_debilidad
    candidata_apertura = ind["es_apertura"] > 0.5

    candidata_entrada_np = candidata_entrada.fillna(False).to_numpy()
    candidata_apertura_np = candidata_apertura.fillna(False).to_numpy()

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    # Simulación secuencial: en cada barra solo se usa el estado acumulado
    # hasta ese punto (posición abierta o no, barras transcurridas desde la
    # entrada). No hay ninguna mirada hacia adelante: la decisión de la
    # barra i depende únicamente de i y de barras anteriores a i.
    en_posicion = False
    barras_desde_entrada = 0
    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            if candidata_apertura_np[i] or barras_desde_entrada >= hold_max:
                salidas[i] = True
                en_posicion = False
                barras_desde_entrada = 0
        else:
            if candidata_entrada_np[i]:
                entradas[i] = True
                en_posicion = True
                barras_desde_entrada = 0

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits