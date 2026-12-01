import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 45, "int"),
    "n_salida": (5, 25, "int"),
    "n_vol": (10, 40, "int"),
    "k_tics": (0.8, 2.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_canal, n_salida, n_vol, k_tics, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    canal_alto = high.shift(1).rolling(window=n_canal, min_periods=n_canal).max()
    canal_bajo_salida = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()
    vol_medio = volume.rolling(window=n_vol, min_periods=n_vol).mean()
    vol_umbral = vol_medio * k_tics

    ruptura_dist = close - canal_alto
    participacion_ratio = volume / vol_medio

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["vol_medio"] = vol_medio
    out["vol_umbral"] = vol_umbral
    out["ruptura_dist"] = ruptura_dist
    out["participacion_ratio"] = participacion_ratio
    return out


def generate_signals(df, n_canal, n_salida, n_vol, k_tics, hold_max):
    ind = indicators(df, n_canal, n_salida, n_vol, k_tics, hold_max)

    close = df["close"]
    volume = df["volume"]

    ruptura = close > ind["canal_alto"]
    participacion = volume > ind["vol_umbral"]

    señal_cruda = ruptura & participacion
    entries = señal_cruda.shift(1, fill_value=False)

    salida_canal = close < ind["canal_bajo_salida"]

    n = len(df)
    entries_arr = entries.to_numpy()
    salida_arr = salida_canal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if salida_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits