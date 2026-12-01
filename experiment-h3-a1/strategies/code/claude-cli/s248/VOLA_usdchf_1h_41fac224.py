import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "k_expansion": (1.2, 3.0, "float"),
    "umbral_cierre": (0.5, 0.85, "float"),
    "m_media": (10, 60, "int"),
    "h_barras": (2, 20, "int"),
}


def indicators(df, n_rango, k_expansion, umbral_cierre, m_media, h_barras):
    rango = df["high"] - df["low"]
    rango_medio_prev = rango.shift(1).rolling(window=n_rango, min_periods=n_rango).mean()

    es_bajista = df["close"] < df["open"]
    posicion_cierre = (df["close"] - df["low"]) / rango.replace(0, np.nan)
    media_movil = df["close"].rolling(window=m_media, min_periods=m_media).mean()

    expansion_ratio = rango / rango_medio_prev

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio_prev"] = rango_medio_prev
    out["expansion_ratio"] = expansion_ratio
    out["es_bajista"] = es_bajista
    out["posicion_cierre"] = posicion_cierre
    out["media_movil"] = media_movil
    out["debajo_media"] = df["close"] < media_movil

    return out


def generate_signals(df, n_rango, k_expansion, umbral_cierre, m_media, h_barras):
    ind = indicators(df, n_rango, k_expansion, umbral_cierre, m_media, h_barras)

    señal_barra = (
        (ind["expansion_ratio"] > k_expansion)
        & ind["es_bajista"]
        & (ind["posicion_cierre"] > umbral_cierre)
        & ind["debajo_media"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    señal = señal_barra.values

    en_posicion = False
    barras_en_pos = 0
    high_señal = np.nan
    low_señal = np.nan
    entrada_pendiente = False
    entrada_referencia = -1

    for i in range(n):
        if entrada_pendiente:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_pos = 0
            high_señal = high[entrada_referencia]
            low_señal = low[entrada_referencia]
            entrada_pendiente = False

        if en_posicion:
            barras_en_pos += 1
            salir = False

            if close[i] > high_señal:
                salir = True
            elif close[i] < low_señal:
                salir = True
            elif barras_en_pos >= h_barras:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False

        if (not en_posicion) and (not entrada_pendiente) and i < n - 1 and señal[i]:
            entrada_pendiente = True
            entrada_referencia = i

    return entries, exits