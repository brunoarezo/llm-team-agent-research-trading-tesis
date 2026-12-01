import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_band": (10, 60, "int"),
    "k_band": (1.0, 3.5, "float"),
    "n_vol": (50, 300, "int"),
    "vol_percentil": (0.80, 0.98, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_band, k_band, n_vol, vol_percentil, hold_max):
    close = df["close"]
    volume = df["volume"]
    low = df["low"]

    media = close.rolling(n_band, min_periods=n_band).mean()
    desv = close.rolling(n_band, min_periods=n_band).std()
    banda_inferior = media - k_band * desv
    banda_superior = media + k_band * desv

    umbral_volumen = volume.rolling(n_vol, min_periods=n_vol).quantile(vol_percentil)

    saturacion = volume > umbral_volumen
    debajo_banda = close < banda_inferior
    no_cierre_en_minimo = close > low

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["banda_superior"] = banda_superior
    out["umbral_volumen"] = umbral_volumen
    out["saturacion"] = saturacion
    out["debajo_banda"] = debajo_banda
    out["no_cierre_en_minimo"] = no_cierre_en_minimo

    return out


def generate_signals(df, n_band, k_band, n_vol, vol_percentil, hold_max):
    ind = indicators(df, n_band, k_band, n_vol, vol_percentil, hold_max)

    señal_bruta = (
        ind["debajo_banda"]
        & ind["saturacion"]
        & ind["no_cierre_en_minimo"]
    )

    # Todas las condiciones evaluadas sobre la barra previa ya cerrada,
    # de modo que se entra tras el impacto y no durante él.
    condicion_entrada = señal_bruta.shift(1).fillna(False)

    media_prev = ind["media"].shift(1)
    close_prev = df["close"].shift(1)
    vuelta_a_media = close_prev > media_prev

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    valid_idx = condicion_entrada.index

    for i in range(n):
        idx = valid_idx[i]

        if en_posicion:
            barras_en_posicion += 1
            condicion_salida = bool(vuelta_a_media.iloc[i]) if not pd.isna(vuelta_a_media.iloc[i]) else False
            if condicion_salida or barras_en_posicion >= hold_max:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
            continue

        if bool(condicion_entrada.iloc[i]):
            entradas.iloc[i] = True
            en_posicion = True
            barras_en_posicion = 0

    return entradas, salidas