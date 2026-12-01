import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_atr": (0.5, 3.0, "float"),
    "vent_atr": (10, 80, "int"),
    "cuantil_tics": (0.75, 0.97, "float"),
    "vent_tics": (100, 800, "int"),
    "hold_barras": (4, 30, "int"),
}


def indicators(df, k_atr, vent_atr, cuantil_tics, vent_tics, hold_barras):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(vent_atr, min_periods=vent_atr).mean()

    caida = (open_ - close) / close

    umbral_caida = k_atr * atr / close

    vol_quantil = volume.rolling(vent_tics, min_periods=vent_tics).quantile(cuantil_tics)

    cond_a = caida > umbral_caida
    cond_b = volume > vol_quantil

    senal_capitulacion = (cond_a & cond_b).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida"] = caida
    out["umbral_caida"] = umbral_caida
    out["vol_quantil"] = vol_quantil
    out["cond_a"] = cond_a.astype(float)
    out["cond_b"] = cond_b.astype(float)
    out["senal_capitulacion"] = senal_capitulacion
    return out


def generate_signals(df, k_atr, vent_atr, cuantil_tics, vent_tics, hold_barras):
    ind = indicators(df, k_atr, vent_atr, cuantil_tics, vent_tics, hold_barras)

    open_ = df["open"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    senal_capitulacion = ind["senal_capitulacion"].fillna(0).astype(bool).to_numpy()
    open_barra_caida = open_.to_numpy()
    low_barra_caida = low.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    open_de_referencia = np.nan

    for t in range(1, n):
        if en_posicion:
            barras_en_posicion += 1
            salir = (close_arr[t] > open_de_referencia) or (barras_en_posicion >= hold_barras)
            if salir:
                exits[t] = True
                en_posicion = False
                barras_en_posicion = 0
                open_de_referencia = np.nan
            continue

        # t-1 es la barra de caida candidata; comprobamos si confirma en t
        caida_prev = senal_capitulacion[t - 1]
        if caida_prev:
            min_caida = low_barra_caida[t - 1]
            min_confirmacion = low_arr[t]
            if min_confirmacion >= min_caida:
                entries[t] = True
                en_posicion = True
                barras_en_posicion = 0
                open_de_referencia = open_barra_caida[t - 1]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits