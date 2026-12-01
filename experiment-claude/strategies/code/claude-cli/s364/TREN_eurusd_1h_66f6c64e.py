import pandas as pd
import numpy as np

PARAM_SPACE = {
    "M": (30, 150, "int"),
    "P": (3, 15, "int"),
    "R": (5, 25, "int"),
    "H": (10, 80, "int"),
    "pos_cierre": (0.55, 0.9, "float"),
}


def indicators(df, M, P, R, H, pos_cierre):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_m = close.rolling(M).mean()
    media_m_prev = media_m.shift(M // 2)
    media_p = close.rolling(P).mean()

    min_r = low.rolling(R).min()
    max_r_prev = high.shift(1).rolling(R).max()

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["media_m"] = media_m
    out["media_m_prev"] = media_m_prev
    out["media_p"] = media_p
    out["min_r"] = min_r
    out["max_r_prev"] = max_r_prev
    out["pos_en_rango"] = pos_en_rango
    return out


def generate_signals(df, M, P, R, H, pos_cierre):
    close = df["close"]
    ind = indicators(df, M, P, R, H, pos_cierre)

    media_m = ind["media_m"]
    media_m_prev = ind["media_m_prev"]
    media_p = ind["media_p"]
    min_r = ind["min_r"]
    pos_en_rango = ind["pos_en_rango"]

    tendencia_alcista = media_m > media_m_prev
    sobre_media = close > media_m
    retroceso_tocado = min_r <= media_p
    cierre_fuerte = pos_en_rango > pos_cierre
    close_sube = close > close.shift(1)

    entries = (
        tendencia_alcista
        & sobre_media
        & retroceso_tocado
        & cierre_fuerte
        & close_sube
    ).fillna(False)

    max_r_prev = ind["max_r_prev"]
    recupera_maximo = close > max_r_prev
    pierde_media = close < media_m

    barras_desde_entrada = pd.Series(np.nan, index=df.index)
    ultima_entrada = -1
    entrada_idx = np.where(entries.values)[0]
    entrada_set = set(entrada_idx.tolist())
    conteo = np.full(len(df), np.nan)
    activo = False
    contador = 0
    for i in range(len(df)):
        if i in entrada_set:
            activo = True
            contador = 0
        elif activo:
            contador += 1
        conteo[i] = contador if activo else np.nan
    tiempo_excedido = pd.Series(conteo, index=df.index) >= H

    exits = (recupera_maximo | pierde_media | tiempo_excedido).fillna(False)

    return entries, exits