import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rango": (10, 40, "int"),
    "compresion_mult": (0.5, 0.8, "float"),
    "ventana_larga": (60, 150, "int"),
    "salida_barras": (3, 8, "int"),
    "hold_max": (10, 40, "int"),
}


def indicators(df, ventana_rango, compresion_mult, ventana_larga, salida_barras, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de las ultimas ventana_rango barras CERRADAS (excluye la barra actual)
    roll_high = high.rolling(ventana_rango).max()
    roll_low = low.rolling(ventana_rango).min()
    rango_actual = (roll_high - roll_low).shift(1)

    # Media del mismo rango sobre la ventana larga previa (tambien desplazada)
    rango_serie = roll_high - roll_low
    rango_media_larga = rango_serie.rolling(ventana_larga).mean().shift(1)

    # Umbral de compresion
    umbral_compresion = compresion_mult * rango_media_larga

    # Maximo de highs de las ventana_rango barras anteriores a la ultima barra cerrada
    # (es decir, excluyendo la barra actual y usando el cierre previo como referencia)
    max_prev = high.shift(1).rolling(ventana_rango).max()

    # Minimo de lows de las ultimas salida_barras barras cerradas (para la salida)
    min_salida = low.shift(1).rolling(salida_barras).min()

    out = pd.DataFrame(index=df.index)
    out["rango_actual"] = rango_actual
    out["rango_media_larga"] = rango_media_larga
    out["umbral_compresion"] = umbral_compresion
    out["max_prev"] = max_prev
    out["min_salida"] = min_salida
    out["close_prev"] = close.shift(1)
    return out


def generate_signals(df, ventana_rango, compresion_mult, ventana_larga, salida_barras, hold_max):
    ind = indicators(df, ventana_rango, compresion_mult, ventana_larga, salida_barras, hold_max)

    comprimido = ind["rango_actual"] < ind["umbral_compresion"]
    ruptura = ind["close_prev"] > ind["max_prev"]

    entries = (comprimido & ruptura).fillna(False)

    close_prev = ind["close_prev"]
    min_salida = ind["min_salida"]
    salida_por_minimo = (close_prev < min_salida).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_arr = salida_por_minimo.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue
        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits