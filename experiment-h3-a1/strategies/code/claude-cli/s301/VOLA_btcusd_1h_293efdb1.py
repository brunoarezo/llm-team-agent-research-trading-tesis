import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 50, "int"),
    "k_expansion": (1.3, 3.5, "float"),
    "k_tics": (1.1, 3.0, "float"),
    "close_pos_umbral": (0.2, 0.45, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_atr, k_expansion, k_tics, close_pos_umbral, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango_rel = (high - low) / close
    rango_rel_media = rango_rel.rolling(window=n_atr, min_periods=n_atr).mean()

    rango = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rango
    close_pos = close_pos.fillna(0.5)

    volumen_media = volume.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["rango_rel_media"] = rango_rel_media
    out["close_pos"] = close_pos
    out["volumen_media"] = volumen_media
    out["ratio_expansion"] = rango_rel / rango_rel_media
    out["ratio_volumen"] = volume / volumen_media
    return out


def generate_signals(df, n_atr, k_expansion, k_tics, close_pos_umbral, hold_max):
    ind = indicators(df, n_atr, k_expansion, k_tics, close_pos_umbral, hold_max)

    expansion = ind["rango_rel"] > (k_expansion * ind["rango_rel_media"])
    cierre_panico = ind["close_pos"] < close_pos_umbral
    volumen_alto = df["volume"] > (k_tics * ind["volumen_media"])

    señal_bruta = expansion & cierre_panico & volumen_alto
    señal_bruta = señal_bruta.fillna(False)

    normalizacion = ind["rango_rel"] < ind["rango_rel_media"]
    normalizacion = normalizacion.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    señal_arr = señal_bruta.to_numpy()
    normal_arr = normalizacion.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if normal_arr[i] or barras_en_posicion >= hold_max:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if i > 0 and señal_arr[i - 1]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entradas = entradas.astype(bool)
    salidas = salidas.astype(bool)

    return entradas, salidas