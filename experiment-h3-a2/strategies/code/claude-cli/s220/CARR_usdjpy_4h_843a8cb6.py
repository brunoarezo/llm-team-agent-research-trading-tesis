import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_lenta": (30, 120, "int"),
    "pendiente_barras": (10, 60, "int"),
    "ventana_rapida": (5, 30, "int"),
    "max_barras": (20, 200, "int"),
}


def indicators(df, ventana_lenta, pendiente_barras, ventana_rapida, max_barras):
    close = df["close"]

    media_lenta = close.rolling(window=ventana_lenta, min_periods=ventana_lenta).mean()
    media_rapida = close.rolling(window=ventana_rapida, min_periods=ventana_rapida).mean()
    media_lenta_pasada = media_lenta.shift(pendiente_barras)
    pendiente_lenta = media_lenta - media_lenta_pasada

    out = pd.DataFrame(index=df.index)
    out["media_lenta"] = media_lenta
    out["media_rapida"] = media_rapida
    out["media_lenta_pasada"] = media_lenta_pasada
    out["pendiente_lenta"] = pendiente_lenta
    out["close"] = close
    return out


def generate_signals(df, ventana_lenta, pendiente_barras, ventana_rapida, max_barras):
    ind = indicators(df, ventana_lenta, pendiente_barras, ventana_rapida, max_barras)

    close = df["close"]
    media_lenta = ind["media_lenta"]
    media_rapida = ind["media_rapida"]
    estructura_ascendente = media_lenta > ind["media_lenta_pasada"]

    condicion_larga = (close > media_lenta) & estructura_ascendente
    condicion_larga = condicion_larga.fillna(False)

    condicion_larga_prev = condicion_larga.shift(1).fillna(False)
    entries = condicion_larga & (~condicion_larga_prev)

    condicion_salida_estructura = (~estructura_ascendente).fillna(True)
    condicion_salida_precio = (close < media_rapida).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_precio_arr = condicion_salida_precio.to_numpy()
    salida_estructura_arr = condicion_salida_estructura.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = (
                salida_precio_arr[i]
                or salida_estructura_arr[i]
                or barras_en_posicion >= max_barras
            )
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits