import pandas as pd
import numpy as np

PARAM_SPACE = {
    "formacion": (60, 200, "int"),
    "confirmacion": (5, 25, "int"),
    "vol_lookback": (100, 400, "int"),
    "atr_periodo": (30, 90, "int"),
    "atr_mult": (1.5, 4.0, "float"),
}


def indicators(df, formacion, confirmacion, vol_lookback, atr_periodo, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret_formacion = close.pct_change(formacion)
    sma_formacion = close.rolling(formacion).mean()
    ret_confirmacion = close.pct_change(confirmacion)

    vol_media_corta = volume.rolling(confirmacion).mean()
    vol_mediana_larga = volume.rolling(vol_lookback).median()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    ret_confirmacion_neg = ret_confirmacion < 0
    dos_barras_neg = ret_confirmacion_neg & ret_confirmacion_neg.shift(1).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["ret_formacion"] = ret_formacion
    out["sma_formacion"] = sma_formacion
    out["ret_confirmacion"] = ret_confirmacion
    out["vol_media_corta"] = vol_media_corta
    out["vol_mediana_larga"] = vol_mediana_larga
    out["atr"] = atr
    out["dos_barras_neg"] = dos_barras_neg
    return out


def generate_signals(df, formacion, confirmacion, vol_lookback, atr_periodo, atr_mult):
    close = df["close"]
    ind = indicators(df, formacion, confirmacion, vol_lookback, atr_periodo, atr_mult)

    cond_formacion_positiva = ind["ret_formacion"] > 0
    cond_sobre_media = close > ind["sma_formacion"]
    cond_confirmacion_positiva = ind["ret_confirmacion"] > 0
    cond_volumen = ind["vol_media_corta"] > ind["vol_mediana_larga"]

    entries = (
        cond_formacion_positiva
        & cond_sobre_media
        & cond_confirmacion_positiva
        & cond_volumen
    ).fillna(False)

    salida_reversion = ind["dos_barras_neg"]
    salida_media = close < ind["sma_formacion"]

    en_posicion = entries.copy()
    stop_loss = pd.Series(False, index=df.index)
    precio_entrada = np.nan
    posicion_abierta = False

    close_vals = close.values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    salida_reversion_vals = salida_reversion.fillna(False).values
    salida_media_vals = salida_media.fillna(False).values
    stop_vals = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not posicion_abierta:
            if entries_vals[i]:
                posicion_abierta = True
                precio_entrada = close_vals[i]
        else:
            atr_actual = atr_vals[i]
            if not np.isnan(atr_actual) and close_vals[i] <= precio_entrada - atr_mult * atr_actual:
                stop_vals[i] = True
                posicion_abierta = False
                precio_entrada = np.nan
            elif salida_reversion_vals[i] or salida_media_vals[i]:
                posicion_abierta = False
                precio_entrada = np.nan

    stop_loss = pd.Series(stop_vals, index=df.index)
    exits = (salida_reversion | salida_media | stop_loss).fillna(False)

    return entries, exits