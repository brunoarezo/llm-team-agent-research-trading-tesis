import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (30, 120, "int"),
    "umbral_atr": (0.3, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_rapida, n_lenta, umbral_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(n_rapida).mean()
    sma_lenta = close.rolling(n_lenta).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_lenta = tr.rolling(n_lenta).mean()

    # Máximo de las n_rapida barras previas (excluye la barra actual, sin lookahead)
    resistencia = high.rolling(n_rapida).max().shift(1)

    # Retroceso actual respecto a la media rápida, medido en unidades de ATR
    retroceso_atr = (sma_rapida - close) / atr_lenta

    out = pd.DataFrame(
        {
            "sma_rapida": sma_rapida,
            "sma_lenta": sma_lenta,
            "atr_lenta": atr_lenta,
            "resistencia": resistencia,
            "retroceso_atr": retroceso_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rapida, n_lenta, umbral_atr, hold_bars):
    ind = indicators(df, n_rapida, n_lenta, umbral_atr, hold_bars)
    close = df["close"]

    tendencia_alcista = ind["sma_rapida"] > ind["sma_lenta"]
    retroceso_suficiente = ind["retroceso_atr"] >= umbral_atr
    datos_validos = ind["atr_lenta"].notna() & ind["resistencia"].notna()

    señal_entrada_bruta = (tendencia_alcista & retroceso_suficiente & datos_validos).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    señal_arr = señal_entrada_bruta.values
    close_arr = close.values
    resistencia_arr = ind["resistencia"].values

    en_posicion = False
    barras_en_posicion = 0
    resistencia_objetivo = np.nan

    for i in range(n):
        if not en_posicion:
            if señal_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
                resistencia_objetivo = resistencia_arr[i]
        else:
            barras_en_posicion += 1
            salida_por_recuperacion = (
                not np.isnan(resistencia_objetivo) and close_arr[i] > resistencia_objetivo
            )
            salida_por_tiempo = barras_en_posicion >= hold_bars

            if salida_por_recuperacion or salida_por_tiempo:
                exits[i] = True
                en_posicion = False
                resistencia_objetivo = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits