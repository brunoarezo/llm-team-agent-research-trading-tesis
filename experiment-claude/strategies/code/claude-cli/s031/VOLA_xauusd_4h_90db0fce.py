import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_media": (10, 60, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.0, 1.5, "float"),
    "max_barras": (3, 30, "int"),
}


def indicators(df, n_atr, n_media, k_entrada, k_salida, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    n_atr_i = int(n_atr)
    n_media_i = int(n_media)

    atr = true_range.rolling(window=n_atr_i, min_periods=n_atr_i).mean()
    media = close.rolling(window=n_media_i, min_periods=n_media_i).mean()

    desv = (close - media) / atr.replace(0, np.nan)

    atr_mediana = atr.rolling(window=100, min_periods=100).median()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["media"] = media
    out["desv"] = desv
    out["atr_mediana"] = atr_mediana
    return out


def generate_signals(df, n_atr, n_media, k_entrada, k_salida, max_barras):
    ind = indicators(df, n_atr, n_media, k_entrada, k_salida, max_barras)
    desv = ind["desv"]
    atr = ind["atr"]
    atr_mediana = ind["atr_mediana"]

    valid = desv.notna() & atr.notna() & atr_mediana.notna()

    filtro_vol = atr > atr_mediana
    entradas = (desv <= -k_entrada) & filtro_vol & valid
    entradas = entradas.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas.to_numpy()
    desv_arr = desv.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    max_barras_i = int(max_barras)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            desv_i = desv_arr[i]
            condicion_recuperacion = (not np.isnan(desv_i)) and (desv_i >= -k_salida)
            condicion_tiempo = barras_en_posicion >= max_barras_i
            if condicion_recuperacion or condicion_tiempo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entradas, exits