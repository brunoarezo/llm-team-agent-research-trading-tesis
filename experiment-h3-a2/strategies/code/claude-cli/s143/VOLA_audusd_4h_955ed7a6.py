import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "pct_compresion": (5.0, 35.0, "float"),
    "ventana_percentil": (100, 400, "int"),
    "n_salida": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, n_canal, pct_compresion, ventana_percentil, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(n_canal).max()
    donchian_low = low.rolling(n_canal).min()
    ancho = (donchian_high - donchian_low) / close

    ancho_prev = ancho.shift(1)

    percentil = ancho_prev.rolling(ventana_percentil).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    high_prev_max = high.shift(1).rolling(n_canal).max()

    sma_salida = close.rolling(n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["ancho_canal"] = ancho
    out["ancho_canal_prev"] = ancho_prev
    out["percentil_compresion"] = percentil
    out["ruptura_nivel"] = high_prev_max
    out["sma_salida"] = sma_salida
    return out


def generate_signals(df, n_canal, pct_compresion, ventana_percentil, n_salida, hold_max):
    ind = indicators(df, n_canal, pct_compresion, ventana_percentil, n_salida, hold_max)

    comprimido = ind["percentil_compresion"] <= pct_compresion
    ruptura = df["close"] > ind["ruptura_nivel"]

    entries = (comprimido & ruptura).fillna(False)

    salida_media = df["close"] < ind["sma_salida"]
    salida_media = salida_media.fillna(False)

    exits = pd.Series(False, index=df.index)
    barras_en_pos = 0
    en_posicion = False

    entries_arr = entries.to_numpy()
    salida_media_arr = salida_media.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_pos += 1
            if salida_media_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits