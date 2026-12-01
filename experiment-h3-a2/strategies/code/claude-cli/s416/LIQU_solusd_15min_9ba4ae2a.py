import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_act": (24, 240, "int"),
    "umbral_act": (0.3, 0.8, "float"),
    "vent_ret": (3, 20, "int"),
    "caida_sigma": (1.0, 3.0, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, vent_act, umbral_act, vent_ret, caida_sigma, hold_max):
    close = df["close"]
    volume = df["volume"]

    vol_media = volume.rolling(vent_act).mean()
    act = volume / vol_media

    ret_vent = close.pct_change(vent_ret)
    ret_1 = close.pct_change(1)
    sigma_ret = ret_1.rolling(vent_act).std()

    sma_ret = close.rolling(vent_ret).mean()

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["ret_vent"] = ret_vent
    out["sigma_ret"] = sigma_ret
    out["umbral_caida"] = -caida_sigma * sigma_ret
    out["sma_ret"] = sma_ret
    return out


def generate_signals(df, vent_act, umbral_act, vent_ret, caida_sigma, hold_max):
    ind = indicators(df, vent_act, umbral_act, vent_ret, caida_sigma, hold_max)
    close = df["close"]

    libro_vacio = ind["act"] < umbral_act
    caida_fuerte = ind["ret_vent"] < ind["umbral_caida"]

    entries = (libro_vacio & caida_fuerte).fillna(False)

    recupero = close > ind["sma_ret"]
    recupero = recupero.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.to_numpy()
    recupero_arr = recupero.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if recupero_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits