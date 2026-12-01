import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "pos_umbral": (0.05, 0.35, "float"),
    "rng_mult": (0.8, 2.5, "float"),
    "act_min": (1.0, 2.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, lookback, pos_umbral, rng_mult, act_min, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low)
    rango_seguro = rango.replace(0.0, np.nan)

    pos = (close - low) / rango_seguro
    pos = pos.fillna(0.5)

    rng_rel = rango / close

    vol_media = volume.rolling(lookback, min_periods=lookback).mean()
    act = volume / vol_media

    rng_media = rng_rel.rolling(lookback, min_periods=lookback).mean()
    rng_ratio = rng_rel / rng_media

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(lookback, min_periods=lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["rango"] = rango
    out["rng_rel"] = rng_rel
    out["rng_media"] = rng_media
    out["rng_ratio"] = rng_ratio
    out["act"] = act
    out["atr"] = atr
    return out


def generate_signals(df, lookback, pos_umbral, rng_mult, act_min, stop_atr):
    ind = indicators(df, lookback, pos_umbral, rng_mult, act_min, stop_atr)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    valido = (df["high"] > df["low"]) & ind["rng_media"].notna() & ind["act"].notna() & ind["atr"].notna()

    condicion_entrada = (
        (ind["pos"] < pos_umbral)
        & (ind["rng_ratio"] > rng_mult)
        & (ind["act"] > act_min)
        & valido
    )

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1
    nivel_max = np.nan
    nivel_stop = np.nan

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = ind["atr"].values
    cond_vals = condicion_entrada.values

    hold_max = lookback * 2

    for i in range(n):
        if not en_posicion:
            if cond_vals[i]:
                entradas.iat[i] = True
                en_posicion = True
                barra_entrada = i
                nivel_max = high_vals[i]
                nivel_stop = low_vals[i] - stop_atr * atr_vals[i]
        else:
            salida = False
            if close_vals[i] > nivel_max:
                salida = True
            elif close_vals[i] < nivel_stop:
                salida = True
            elif (i - barra_entrada) >= hold_max:
                salida = True

            if salida:
                salidas.iat[i] = True
                en_posicion = False
                barra_entrada = -1
                nivel_max = np.nan
                nivel_stop = np.nan

    return entradas, salidas