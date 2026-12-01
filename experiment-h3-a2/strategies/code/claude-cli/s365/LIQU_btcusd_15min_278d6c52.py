import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_fast": (2, 12, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "k_act": (1.2, 4.0, "float"),
    "k_tp": (0.5, 4.0, "float"),
    "k_stop": (0.5, 4.0, "float"),
}


def indicators(df, n_fast, k_caida, k_act, k_tp, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    ret_1 = close.pct_change()
    vol = ret_1.rolling(96).std().shift(1)
    ret_n = close / close.shift(n_fast) - 1

    vol_media = volume.rolling(96).mean().shift(1)
    act = volume / vol_media

    rng = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rng

    caida_normalizada = ret_n / (vol * math.sqrt(n_fast))

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol"] = vol
    out["act"] = act
    out["pos_en_rango"] = pos_en_rango
    out["caida_normalizada"] = caida_normalizada
    out["cierra_debajo_apertura"] = close < open_

    return out


def generate_signals(df, n_fast, k_caida, k_act, k_tp, k_stop):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n_fast, k_caida, k_act, k_tp, k_stop)
    ret_n = ind["ret_n"]
    vol = ind["vol"]
    act = ind["act"]
    pos_en_rango = ind["pos_en_rango"]

    cond_caida = ret_n <= (-k_caida * vol * math.sqrt(n_fast))
    cond_act = act >= k_act
    cond_cierre_debil = (pos_en_rango <= (1.0 / 3.0)) | (close < open_)

    valid = vol.notna() & act.notna() & ret_n.notna() & pos_en_rango.notna()

    raw_entry = cond_caida & cond_act & cond_cierre_debil & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    vol_entrada = np.nan
    barras_en_posicion = 0
    hold_max = 20

    close_vals = close.values
    vol_vals = vol.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            precio_actual = close_vals[i]
            tp_nivel = precio_entrada + k_tp * vol_entrada * precio_entrada
            stop_nivel = precio_entrada - k_stop * vol_entrada * precio_entrada

            salir = False
            if precio_actual >= tp_nivel:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            elif precio_actual <= stop_nivel:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                vol_entrada = np.nan
                barras_en_posicion = 0
        else:
            if raw_entry_vals[i] and not np.isnan(vol_vals[i]):
                entries.iloc[i] = True
                en_posicion = True
                precio_entrada = close_vals[i]
                vol_entrada = vol_vals[i]
                barras_en_posicion = 0

    return entries, exits