import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "periodo": (60, 150, "int"),
    "k_entrada": (1.2, 3.5, "float"),
    "stop_k": (2.5, 5.5, "float"),
    "hold_max": (12, 60, "int"),
}


def indicators(df, periodo, k_entrada, stop_k, hold_max):
    close = df["close"]

    media = close.rolling(periodo, min_periods=periodo).mean()
    ret = close.pct_change()
    desv_ret = ret.rolling(periodo, min_periods=periodo).std()
    desv_precio = desv_ret * close

    banda_entrada = media - k_entrada * desv_precio
    banda_stop = media - stop_k * desv_precio

    dist_z = (close - media) / desv_precio

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv_precio"] = desv_precio
    out["banda_entrada"] = banda_entrada
    out["banda_stop"] = banda_stop
    out["dist_z"] = dist_z
    out["close_prev"] = close.shift(1)
    return out


def generate_signals(df, periodo, k_entrada, stop_k, hold_max):
    close = df["close"]
    ind = indicators(df, periodo, k_entrada, stop_k, hold_max)

    media = ind["media"]
    banda_entrada = ind["banda_entrada"]
    banda_stop = ind["banda_stop"]
    close_prev = ind["close_prev"]

    valido = media.notna() & banda_entrada.notna() & banda_stop.notna() & close_prev.notna()

    entrada_cruda = (
        valido
        & (close < banda_entrada)
        & (close > close_prev)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    media_vals = media.values
    banda_stop_vals = banda_stop.values
    entrada_vals = entrada_cruda.values

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            salir = False

            if not math.isnan(media_vals[i]) and close_vals[i] > media_vals[i]:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            elif not math.isnan(banda_stop_vals[i]) and close_vals[i] < banda_stop_vals[i]:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entrada_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits