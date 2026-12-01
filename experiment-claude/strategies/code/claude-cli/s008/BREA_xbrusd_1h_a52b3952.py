import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (12, 48, "int"),
    "umbral_r": (0.10, 0.60, "float"),
    "atr_mult": (0.8, 3.0, "float"),
    "max_barras": (8, 48, "int"),
}


def indicators(df, lookback, umbral_r, atr_mult, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    range_max = prev_high.rolling(lookback).max()
    range_min = prev_low.rolling(lookback).min()
    rango_previo = range_max - range_min

    nivel_ruptura = range_max + umbral_r * rango_previo

    vol_mediana = volume.shift(1).rolling(lookback).median()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_previo"] = rango_previo
    out["nivel_ruptura"] = nivel_ruptura
    out["vol_mediana"] = vol_mediana
    out["atr"] = atr
    return out


def generate_signals(df, lookback, umbral_r, atr_mult, max_barras):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, lookback, umbral_r, atr_mult, max_barras)
    nivel_ruptura = ind["nivel_ruptura"]
    vol_mediana = ind["vol_mediana"]
    atr = ind["atr"]

    entradas = (close > nivel_ruptura) & (volume > vol_mediana)
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    max_desde_entrada = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    entradas_vals = entradas.values

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            atr_actual = atr_vals[i]
            trailing_stop = (
                max_desde_entrada - atr_mult * atr_actual
                if not np.isnan(atr_actual)
                else -np.inf
            )

            salir_trailing = close_vals[i] < trailing_stop
            salir_tiempo = barras_en_pos >= max_barras

            if salir_trailing or salir_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
                max_desde_entrada = -np.inf
        else:
            if entradas_vals[i]:
                en_posicion = True
                barras_en_pos = 0
                max_desde_entrada = close_vals[i]

    return entradas, salidas