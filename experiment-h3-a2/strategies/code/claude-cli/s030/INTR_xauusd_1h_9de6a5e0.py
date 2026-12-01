import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ref": (6, 14, "int"),
    "n_filtro": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "min_desplazamiento": (0.0, 1.5, "float"),
}


def indicators(df, hora_ref, n_filtro, hold_bars, min_desplazamiento):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]
    high = df["high"]

    hour = df.index.hour
    es_barra_ref = pd.Series(hour == hora_ref, index=df.index)

    # Desplazamiento (impulso) de la barra: cierre - apertura, en unidades de ATR simple
    desplazamiento = close - open_

    # Volatilidad de referencia para normalizar el desplazamiento (usa solo barras pasadas)
    rango_medio = (high - low).rolling(n_filtro, min_periods=n_filtro).mean()
    desplazamiento_norm = desplazamiento / rango_medio.replace(0, np.nan)

    # Media móvil de tendencia (sesgo de continuación), solo con datos pasados
    media_movil = close.rolling(n_filtro, min_periods=n_filtro).mean()

    # Cierre de la barra anterior
    cierre_prev = close.shift(1)

    # Mínimo de la barra de referencia, propagado hacia adelante mientras dura el hold
    minimo_ref = low.where(es_barra_ref).ffill()

    out = pd.DataFrame(index=df.index)
    out["es_barra_ref"] = es_barra_ref
    out["desplazamiento"] = desplazamiento
    out["desplazamiento_norm"] = desplazamiento_norm
    out["media_movil"] = media_movil
    out["cierre_prev"] = cierre_prev
    out["minimo_ref"] = minimo_ref
    return out


def generate_signals(df, hora_ref, n_filtro, hold_bars, min_desplazamiento):
    ind = indicators(df, hora_ref, n_filtro, hold_bars, min_desplazamiento)
    close = df["close"]

    condicion_ref = (
        ind["es_barra_ref"]
        & (close > df["open"])
        & (close > ind["cierre_prev"])
        & (close > ind["media_movil"])
        & (ind["desplazamiento_norm"] > min_desplazamiento)
    )

    # Entrada en la barra siguiente a la barra de referencia válida (sin mirar al futuro:
    # la señal de la barra actual se basa en si la barra ANTERIOR fue la barra de referencia válida)
    entries = condicion_ref.shift(1, fill_value=False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    minimo_ref_arr = ind["minimo_ref"].to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()

    en_posicion = False
    barras_transcurridas = 0
    nivel_stop = np.nan

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_transcurridas += 1
            salida_por_tiempo = barras_transcurridas >= hold_bars
            salida_por_stop = (not np.isnan(nivel_stop)) and (close_arr[i] < nivel_stop)
            if salida_por_tiempo or salida_por_stop:
                exits_arr[i] = True
                en_posicion = False
                barras_transcurridas = 0
                nivel_stop = np.nan

        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            barras_transcurridas = 0
            nivel_stop = minimo_ref_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries.fillna(False), exits.fillna(False)