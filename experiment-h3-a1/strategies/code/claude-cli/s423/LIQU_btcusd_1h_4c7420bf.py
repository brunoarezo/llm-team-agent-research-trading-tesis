import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_lookback": (24, 200, "int"),
    "act_mult": (0.3, 0.9, "float"),
    "ma_tendencia": (20, 220, "int"),
    "hold_max": (2, 16, "int"),
}


def indicators(df, act_lookback, act_mult, ma_tendencia, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_media = volume.rolling(act_lookback, min_periods=act_lookback).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr_media = tr.rolling(act_lookback, min_periods=act_lookback).mean()

    ma_tend = close.rolling(ma_tendencia, min_periods=ma_tendencia).mean()

    umbral_actividad = vol_media * act_mult

    out = pd.DataFrame(index=df.index)
    out["volumen"] = volume
    out["vol_media"] = vol_media
    out["umbral_actividad"] = umbral_actividad
    out["rango_verdadero"] = tr
    out["tr_media"] = tr_media
    out["ma_tendencia"] = ma_tend
    out["vacio_liquidez"] = (volume < umbral_actividad) & (tr < tr_media)
    out["tendencia_alcista"] = close > ma_tend
    return out


def generate_signals(df, act_lookback, act_mult, ma_tendencia, hold_max):
    ind = indicators(df, act_lookback, act_mult, ma_tendencia, hold_max)

    entradas_cond = (
        ind["vacio_liquidez"]
        & ind["tendencia_alcista"]
        & ind["vol_media"].notna()
        & ind["tr_media"].notna()
        & ind["ma_tendencia"].notna()
    )

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    volumen = ind["volumen"].to_numpy()
    vol_media = ind["vol_media"].to_numpy()
    cond_entrada = entradas_cond.to_numpy()

    en_posicion = False
    barras_en_posicion = 0
    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if cond_entrada[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            liquidez_volvio = (
                not np.isnan(vol_media[i]) and volumen[i] > vol_media[i]
            )
            if liquidez_volvio or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas