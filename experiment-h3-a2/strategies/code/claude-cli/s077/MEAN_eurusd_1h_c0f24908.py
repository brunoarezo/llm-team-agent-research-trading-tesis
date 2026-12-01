import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo": (10, 40, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "vol_mult": (0.4, 1.2, "float"),
    "vol_periodo": (10, 40, "int"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, periodo, k_desv, vol_mult, vol_periodo, hold_max):
    close = df["close"]
    volume = df["volume"]

    media = close.rolling(periodo).mean()
    desv = close.rolling(periodo).std()
    banda_inferior = media - k_desv * desv

    vol_media = volume.rolling(vol_periodo).mean()

    dist_z = (close - media) / desv.replace(0, np.nan)
    vol_ratio = volume / vol_media.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["dist_z"] = dist_z
    return out


def generate_signals(df, periodo, k_desv, vol_mult, vol_periodo, hold_max):
    close = df["close"]
    ind = indicators(df, periodo, k_desv, vol_mult, vol_periodo, hold_max)

    sobreextendido = close < ind["banda_inferior"]
    agotamiento = ind["vol_ratio"] < vol_mult

    entries = (sobreextendido & agotamiento).fillna(False)

    recupera_media = close >= ind["media"]
    salida_media = recupera_media.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_media_arr = salida_media.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_media_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits