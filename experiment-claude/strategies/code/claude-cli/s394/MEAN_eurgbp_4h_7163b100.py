import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_media": (10, 100, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "factor_contraccion": (0.5, 1.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, ventana_media, k_banda, factor_contraccion, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Datos cerrados y desplazados una barra para evitar mirar el futuro
    close_shift = close.shift(1)
    high_shift = high.shift(1)
    low_shift = low.shift(1)
    prev_close_shift = prev_close.shift(1)

    media = close_shift.rolling(ventana_media, min_periods=ventana_media).mean()
    desviacion = close_shift.rolling(ventana_media, min_periods=ventana_media).std()
    banda_inferior = media - k_banda * desviacion

    tr1 = high_shift - low_shift
    tr2 = (high_shift - prev_close_shift).abs()
    tr3 = (low_shift - prev_close_shift).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(ventana_media, min_periods=ventana_media).mean()
    ventana_mediana = ventana_media * 4
    atr_mediana = atr.rolling(ventana_mediana, min_periods=ventana_mediana).median()

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["close_shift"] = close_shift
    return out


def generate_signals(df, ventana_media, k_banda, factor_contraccion, hold_max):
    ind = indicators(df, ventana_media, k_banda, factor_contraccion, hold_max)
    close_shift = ind["close_shift"]
    media = ind["media"]
    banda_inferior = ind["banda_inferior"]
    atr = ind["atr"]
    atr_mediana = ind["atr_mediana"]

    sobreventa = close_shift < banda_inferior
    contraccion = atr < (factor_contraccion * atr_mediana)

    condicion_valida = (
        media.notna()
        & banda_inferior.notna()
        & atr.notna()
        & atr_mediana.notna()
    )

    entradas_raw = sobreventa & contraccion & condicion_valida
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    media_arr = media.values
    close_shift_arr = close_shift.values
    entradas_raw_arr = entradas_raw.values

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            recupero_media = (
                not np.isnan(close_shift_arr[i])
                and not np.isnan(media_arr[i])
                and close_shift_arr[i] > media_arr[i]
            )
            if recupero_media or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_raw_arr[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas