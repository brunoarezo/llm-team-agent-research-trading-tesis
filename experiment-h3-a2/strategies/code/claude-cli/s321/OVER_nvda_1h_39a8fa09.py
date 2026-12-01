import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (9, 23, "int"),
    "sma_filtro": (5, 50, "int"),
    "umbral_sma": (-0.05, 0.05, "float"),
    "max_barras_espera": (3, 20, "int"),
}


def indicators(df, hora_cierre, sma_filtro, umbral_sma, max_barras_espera):
    close = df["close"]

    sma = close.rolling(window=sma_filtro, min_periods=sma_filtro).mean()
    dist_relativa = close / sma - 1.0

    idx = pd.DatetimeIndex(df.index)
    hora = pd.Series(idx.hour, index=df.index).astype(float)
    fecha = pd.Series(idx.normalize(), index=df.index)
    # Compara solo con la barra ANTERIOR (shift positivo = pasado): no usa
    # información futura, solo detecta si la barra actual empieza un día
    # distinto al de la barra que la precede.
    fecha_prev = fecha.shift(1)
    es_primera_barra_dia = (fecha != fecha_prev).astype(float)
    es_primera_barra_dia.iloc[0] = 0.0

    es_hora_cierre = (hora == float(hora_cierre)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_filtro"] = sma
    out["dist_relativa_sma"] = dist_relativa
    out["hora"] = hora
    out["es_primera_barra_dia"] = es_primera_barra_dia
    out["es_hora_cierre"] = es_hora_cierre
    return out


def generate_signals(df, hora_cierre, sma_filtro, umbral_sma, max_barras_espera):
    ind = indicators(df, hora_cierre, sma_filtro, umbral_sma, max_barras_espera)

    close = df["close"]
    sma = ind["sma_filtro"]

    # Filtro de tendencia: solo se compra el cierre de la última barra si
    # ese cierre está por encima de su media móvil (más un margen continuo
    # ajustable con umbral_sma). Usa solo datos ya cerrados de la propia barra.
    filtro_ok = (close > sma * (1.0 + umbral_sma)) & sma.notna()

    # Candidata a entrada: la barra cuya hora coincide con la hora de cierre
    # de sesión configurada (hora_cierre), determinada únicamente por el
    # timestamp de la propia barra ya formada. No mira barras futuras.
    candidato_entrada = (ind["es_hora_cierre"] > 0.5) & filtro_ok

    # Primera barra de un día distinto al de la barra anterior: se calcula
    # comparando con shift(1) (información pasada), nunca con shift(-1).
    es_primera_barra_dia = ind["es_primera_barra_dia"] > 0.5

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    cand = candidato_entrada.to_numpy()
    nuevo_dia = es_primera_barra_dia.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        salio_esta_barra = False
        if en_posicion:
            barras_en_posicion += 1
            if nuevo_dia[i]:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                salio_esta_barra = True
            elif barras_en_posicion >= max_barras_espera:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                salio_esta_barra = True

        if not en_posicion and cand[i] and not salio_esta_barra:
            entries_arr[i] = True
            en_posicion = True
            barras_en_posicion = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits