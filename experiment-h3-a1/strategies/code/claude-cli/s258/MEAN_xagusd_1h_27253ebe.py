import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "k_sigma": (0.8, 3.0, "float"),
    "vol_mult": (1.1, 3.0, "float"),
    "hold_max": (3, 24, "int"),
    "hora_ini": (6, 14, "int"),
}

_HORA_FIN_OFFSET = 7  # ventana fija de 7 horas de solape Londres-NY


def indicators(df, vol_n, k_sigma, vol_mult, hold_max, hora_ini):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_n, min_periods=vol_n).std()

    vol_ma = volume.rolling(vol_n, min_periods=vol_n).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    hora_fin = (hora_ini + _HORA_FIN_OFFSET) % 24

    if hora_ini <= hora_fin:
        en_ventana = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_ini) | (hora < hora_fin)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["umbral_caida"] = -k_sigma * ret_std
    out["volumen"] = volume
    out["vol_ma"] = vol_ma
    out["ratio_volumen"] = volume / vol_ma
    out["en_ventana_horaria"] = en_ventana.astype(int)
    out["barra_estabiliza"] = (close > open_).astype(int)
    out["low_prev"] = low
    out["close_prev2"] = close.shift(2)

    return out


def generate_signals(df, vol_n, k_sigma, vol_mult, hold_max, hora_ini):
    ind = indicators(df, vol_n, k_sigma, vol_mult, hold_max, hora_ini)
    close = df["close"]
    open_ = df["open"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ret_prev = ind["ret"].shift(1)
    umbral_prev = ind["umbral_caida"].shift(1)
    ratio_vol_prev = ind["ratio_volumen"].shift(1)
    low_prev = ind["low_prev"].shift(1)
    close_prev2 = ind["close_prev2"]
    en_ventana = ind["en_ventana_horaria"] == 1
    estabiliza = close > open_

    condicion_caida = ret_prev < umbral_prev
    condicion_volumen = ratio_vol_prev > vol_mult
    condicion_entrada = condicion_caida & condicion_volumen & estabiliza & en_ventana

    en_posicion = False
    barras_en_posicion = 0
    nivel_objetivo = np.nan
    nivel_invalidacion = np.nan

    close_vals = close.values
    entrada_vals = condicion_entrada.values
    low_prev_vals = low_prev.values

    for i in range(n):
        if not en_posicion:
            if entrada_vals[i] and not math.isnan(close_prev2.iloc[i]) and not math.isnan(low_prev_vals[i]):
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_objetivo = close_prev2.iloc[i]
                nivel_invalidacion = low_prev_vals[i]
        else:
            barras_en_posicion += 1
            precio_actual = close_vals[i]

            salir = False
            if not math.isnan(nivel_objetivo) and precio_actual > nivel_objetivo:
                salir = True
            if not math.isnan(nivel_invalidacion) and precio_actual < nivel_invalidacion:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_objetivo = np.nan
                nivel_invalidacion = np.nan

    return entries, exits