import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "ma_larga": (50, 150, "int"),
    "k_desv": (1.0, 3.0, "float"),
    "tic_mult": (1.0, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, ma_larga, k_desv, tic_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma_media = close.rolling(ma_n).mean()
    ma_std = close.rolling(ma_n).std()
    banda_inferior = ma_media - k_desv * ma_std

    ma_larga_media = close.rolling(ma_larga).mean()

    tendencia_alcista = ma_media > ma_larga_media

    # Actividad de tics normalizada: volumen de la barra vs media de las
    # últimas ma_n barras CERRADAS (excluye la barra actual del promedio)
    vol_media_previa = volume.shift(1).rolling(ma_n).mean()
    ratio_tics = volume / vol_media_previa

    out = pd.DataFrame(index=df.index)
    out["ma_media"] = ma_media
    out["ma_std"] = ma_std
    out["banda_inferior"] = banda_inferior
    out["ma_larga_media"] = ma_larga_media
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["ratio_tics"] = ratio_tics
    out["umbral_tics"] = tic_mult
    return out


def generate_signals(df, ma_n, ma_larga, k_desv, tic_mult, hold_max):
    ind = indicators(df, ma_n, ma_larga, k_desv, tic_mult, hold_max)
    close = df["close"]

    toque_banda = close < ind["banda_inferior"]
    tendencia_ok = ind["tendencia_alcista"] > 0.5
    actividad_ok = ind["ratio_tics"] > tic_mult

    entries_raw = toque_banda & tendencia_ok & actividad_ok
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    media = ind["ma_media"].values
    close_vals = close.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not en_posicion:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            objetivo_alcanzado = (
                not np.isnan(media[i]) and close_vals[i] >= media[i]
            )
            limite_tiempo = barras_en_posicion >= hold_max
            if objetivo_alcanzado or limite_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits