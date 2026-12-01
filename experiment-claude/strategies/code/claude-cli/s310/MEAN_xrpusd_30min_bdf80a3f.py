import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_caida": (4, 20, "int"),
    "n_vol": (20, 80, "int"),
    "k_entrada": (1.0, 4.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_caida, n_vol, k_entrada, hold_max):
    close = df["close"]
    log_ret_1b = np.log(close / close.shift(1))

    ret_acumulado = np.log(close / close.shift(n_caida))
    desviacion = log_ret_1b.rolling(n_vol).std()
    umbral_caida = -k_entrada * desviacion * math.sqrt(n_caida)

    min_previo = df["low"].shift(1).rolling(n_caida).min()
    sma_vol = close.rolling(n_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_acumulado"] = ret_acumulado
    out["desviacion"] = desviacion
    out["umbral_caida"] = umbral_caida
    out["min_previo"] = min_previo
    out["sma_vol"] = sma_vol
    return out


def generate_signals(df, n_caida, n_vol, k_entrada, hold_max):
    ind = indicators(df, n_caida, n_vol, k_entrada, hold_max)
    close = df["close"]

    caida_extrema = ind["ret_acumulado"] < ind["umbral_caida"]
    nueva_caida = close < ind["min_previo"]

    entries = (caida_extrema & nueva_caida).fillna(False)

    recuperacion = close > ind["sma_vol"]

    entries_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits = pd.Series(False, index=df.index)
    recuperacion_np = recuperacion.to_numpy()

    en_posicion = False
    barra_entrada = -1
    for i in range(n):
        if not en_posicion:
            if entries.iat[i]:
                en_posicion = True
                barra_entrada = i
        else:
            transcurridas = i - barra_entrada
            if recuperacion_np[i] or transcurridas >= hold_max:
                exits.iat[i] = True
                en_posicion = False

    return entries, exits