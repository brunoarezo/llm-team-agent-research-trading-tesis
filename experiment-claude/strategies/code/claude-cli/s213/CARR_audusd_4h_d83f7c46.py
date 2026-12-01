import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (50, 250, "int"),      # media larga: estructura de carry / tendencia intacta
    "n_corta": (5, 30, "int"),        # media corta: nivel de referencia del retroceso somero
    "n_ventana": (3, 20, "int"),      # nº de barras hacia atrás donde buscar el retroceso
    "max_barras": (10, 120, "int"),   # duración máxima de la posición (barras de 4h)
}


def indicators(df, n_larga, n_corta, n_ventana, max_barras):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ma_larga = close.rolling(n_larga, min_periods=n_larga).mean()
    ma_corta = close.rolling(n_corta, min_periods=n_corta).mean()

    # Estructura de carry intacta: precio por encima de la media larga
    trend_intacto = (close > ma_larga).astype(float)

    # Hubo retroceso: el mínimo de la barra tocó por debajo de la media corta
    toco_bajo_media_corta = (low < ma_corta).astype(float)

    # ¿Ocurrió ese toque en alguna de las últimas n_ventana barras (incluida la actual)?
    retroceso_en_ventana = toco_bajo_media_corta.rolling(n_ventana, min_periods=1).max()

    # Reanudación confirmada sobre barra cerrada: cierra alcista y por encima del máximo previo
    prev_high = high.shift(1)
    reanudacion = ((close > open_) & (close > prev_high)).astype(float)

    out = pd.DataFrame(
        {
            "ma_larga": ma_larga,
            "ma_corta": ma_corta,
            "trend_intacto": trend_intacto,
            "toco_bajo_media_corta": toco_bajo_media_corta,
            "retroceso_en_ventana": retroceso_en_ventana,
            "prev_high": prev_high,
            "reanudacion": reanudacion,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_larga, n_corta, n_ventana, max_barras):
    ind = indicators(df, n_larga, n_corta, n_ventana, max_barras)
    close = df["close"]

    entradas_raw = (
        (close > ind["ma_larga"])
        & (ind["retroceso_en_ventana"] > 0)
        & (ind["reanudacion"] > 0)
    ).fillna(False)

    salida_tendencia = (close < ind["ma_larga"]).fillna(False)

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    entradas_raw_vals = entradas_raw.to_numpy()
    salida_tendencia_vals = salida_tendencia.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(len(df)):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_tendencia_vals[i] or barras_en_posicion >= max_barras:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas