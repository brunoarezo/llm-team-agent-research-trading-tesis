import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "hora_salida": (5, 9, "int"),
    "vol_n": (10, 40, "int"),
    "vol_max": (1.2, 3.0, "float"),
}


def indicators(df, hora_entrada, hora_salida, vol_n, vol_max):
    hora_entrada = int(round(hora_entrada))
    hora_salida = int(round(hora_salida))
    vol_n = int(round(vol_n))

    close = df["close"]
    ret = np.log(close / close.shift(1))

    vol_real = ret.rolling(vol_n).std()
    vol_mediana = vol_real.rolling(200).median()
    vol_ratio = vol_real / vol_mediana

    hour = df.index.hour
    es_hora_entrada = pd.Series(hour == hora_entrada, index=df.index)
    es_hora_salida = pd.Series(hour == hora_salida, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["retorno_log"] = ret
    out["vol_realizada"] = vol_real
    out["vol_mediana200"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    out["es_hora_entrada"] = es_hora_entrada
    out["es_hora_salida"] = es_hora_salida
    return out


def generate_signals(df, hora_entrada, hora_salida, vol_n, vol_max):
    ind = indicators(df, hora_entrada, hora_salida, vol_n, vol_max)

    vol_ok = ind["vol_ratio"] <= vol_max
    vol_ok = vol_ok.fillna(False)

    entries = ind["es_hora_entrada"] & vol_ok
    exits = ind["es_hora_salida"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits