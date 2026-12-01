import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "w": (8, 26, "int"),
    "theta": (0.25, 0.85, "float"),
}

MITAD = 0.5
VENTANA_SIGMA = 120


def indicators(df, w, theta):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    sigma_fija = log_ret.rolling(VENTANA_SIGMA).std().shift(1)

    desplazamiento = close - close.shift(w)
    m = desplazamiento / (sigma_fija * math.sqrt(w) * close)

    piso_n = max(2, math.ceil(w / 8))
    piso_rodante = low.rolling(piso_n).min().shift(1)

    rango = high - low
    pos_rango = (close - low) / rango.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sigma_fija"] = sigma_fija
    out["m"] = m
    out["piso_rodante"] = piso_rodante
    out["pos_rango"] = pos_rango
    return out


def generate_signals(df, w, theta):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    ind = indicators(df, w, theta)
    m = ind["m"]
    piso_rodante = ind["piso_rodante"]
    pos_rango = ind["pos_rango"]

    rango = high - low
    mitad_alta = close >= (low + MITAD * rango)
    mitad_baja = close < (low + MITAD * rango)

    if hasattr(idx, "hour"):
        hora = pd.Series(idx.hour, index=idx)
    else:
        hora = pd.Series(0, index=idx)
    operable = hora != 0

    cond_entrada_base = (m >= theta) & mitad_alta & operable
    cond_entrada_base = cond_entrada_base.fillna(False)

    cond_salida_base = (close < piso_rodante) & mitad_baja & operable
    cond_salida_base = cond_salida_base.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cond_entrada_arr = cond_entrada_base.to_numpy()
    cond_salida_arr = cond_salida_base.to_numpy()
    operable_arr = operable.to_numpy()

    h = int(np.clip(round(1.5 * w), 8, 40))

    en_posicion = False
    barra_entrada = -1
    salida_pendiente = False

    for i in range(n):
        if not en_posicion:
            if cond_entrada_arr[i]:
                entries[i] = True
                en_posicion = True
                barra_entrada = i
                salida_pendiente = False
        else:
            tope_alcanzado = (i - barra_entrada) >= h

            if salida_pendiente:
                if operable_arr[i]:
                    exits[i] = True
                    en_posicion = False
                    salida_pendiente = False
                    continue
                else:
                    if tope_alcanzado:
                        exits[i] = True
                        en_posicion = False
                        salida_pendiente = False
                    continue

            if cond_salida_arr[i]:
                exits[i] = True
                en_posicion = False
            elif tope_alcanzado:
                if operable_arr[i]:
                    exits[i] = True
                    en_posicion = False
                else:
                    salida_pendiente = True

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits