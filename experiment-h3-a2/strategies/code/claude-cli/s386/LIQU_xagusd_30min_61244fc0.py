import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "mult_tics": (1.0, 3.0, "float"),
    "absorcion_frac": (0.4, 0.8, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, lookback, mult_tics, absorcion_frac, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # mínimo de los 'lookback' periodos anteriores, excluyendo la barra actual
    min_prev = low.shift(1).rolling(window=lookback, min_periods=lookback).min()

    # media de volumen de tics de las últimas 50 barras, excluyendo la barra actual
    vol_media_50 = volume.shift(1).rolling(window=50, min_periods=50).mean()

    rango = (high - low)
    # nivel de cierre dentro del rango de la propia barra (0 = low, 1 = high)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_cierre_rango = np.where(rango > 0, (close - low) / rango, np.nan)
    pos_cierre_rango = pd.Series(pos_cierre_rango, index=df.index)

    umbral_absorcion = low + absorcion_frac * rango

    barrido_minimo = low < min_prev
    expansion_tics = volume > (mult_tics * vol_media_50)
    absorcion_confirmada = close > umbral_absorcion

    out = pd.DataFrame(index=df.index)
    out["min_prev"] = min_prev
    out["vol_media_50"] = vol_media_50
    out["pos_cierre_rango"] = pos_cierre_rango
    out["umbral_absorcion"] = umbral_absorcion
    out["barrido_minimo"] = barrido_minimo
    out["expansion_tics"] = expansion_tics
    out["absorcion_confirmada"] = absorcion_confirmada

    return out


def generate_signals(df, lookback, mult_tics, absorcion_frac, hold_bars):
    ind = indicators(df, lookback, mult_tics, absorcion_frac, hold_bars)

    señal_cruda = (
        ind["barrido_minimo"]
        & ind["expansion_tics"]
        & ind["absorcion_confirmada"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1
    high_entrada = np.nan

    high_vals = df["high"].values
    close_vals = df["close"].values
    señal_vals = señal_cruda.values

    for i in range(n):
        if not en_posicion:
            if señal_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                high_entrada = high_vals[i]
        else:
            objetivo_cumplido = close_vals[i] > high_entrada
            tiempo_agotado = (i - barra_entrada) >= hold_bars
            if objetivo_cumplido or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                high_entrada = np.nan

    return entries, exits