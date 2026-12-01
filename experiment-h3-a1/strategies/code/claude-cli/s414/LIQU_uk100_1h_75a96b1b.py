import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_window": (10, 100, "int"),
    "act_bajo": (0.3, 0.9, "float"),
    "ret_sigmas": (0.5, 3.0, "float"),
    "ult_barras": (5, 50, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, act_window, act_bajo, ret_sigmas, ult_barras, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1

    vol_media = volume.rolling(act_window).mean().shift(1)
    act_rel = volume / vol_media

    sigma = ret.rolling(act_window).std().shift(1)

    min_prev = close.shift(1).rolling(ult_barras).min()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_media"] = vol_media
    out["act_rel"] = act_rel
    out["sigma"] = sigma
    out["min_prev"] = min_prev
    out["umbral_ret"] = -ret_sigmas * sigma
    return out


def generate_signals(df, act_window, act_bajo, ret_sigmas, ult_barras, hold_bars):
    close = df["close"]
    ind = indicators(df, act_window, act_bajo, ret_sigmas, ult_barras, hold_bars)

    act_rel = ind["act_rel"]
    ret = ind["ret"]
    sigma = ind["sigma"]
    min_prev = ind["min_prev"]

    libro_fino = act_rel <= act_bajo
    desplazamiento_adverso = ret <= (-ret_sigmas * sigma)
    estructura_ok = close > min_prev

    cond_entrada = libro_fino & desplazamiento_adverso & estructura_ok
    cond_entrada = cond_entrada.fillna(False)

    es_ultima_del_dia = df.index.to_series().groupby(df.index.date).transform(
        lambda s: s == s.max()
    )
    es_ultima_del_dia = pd.Series(es_ultima_del_dia.values, index=df.index)

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    close_vals = close.values
    cond_vals = cond_entrada.values
    ultima_vals = es_ultima_del_dia.values

    en_posicion = False
    close_ref = None
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salir = False
            if close_vals[i] > close_ref:
                salir = True
            elif barras_en_pos >= hold_bars:
                salir = True
            elif ultima_vals[i]:
                salir = True

            if salir:
                salidas[i] = True
                en_posicion = False
                close_ref = None
                barras_en_pos = 0
                continue

        if (not en_posicion) and cond_vals[i] and not ultima_vals[i]:
            entradas[i] = True
            en_posicion = True
            close_ref = close_vals[i - 1] if i > 0 else close_vals[i]
            barras_en_pos = 0

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)
    return entradas, salidas