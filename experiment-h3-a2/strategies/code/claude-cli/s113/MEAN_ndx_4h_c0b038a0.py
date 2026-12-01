import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "caida_n": (3, 12, "int"),
    "caida_k": (0.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ma_n, caida_n, caida_k, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_n).mean()

    ret = close.pct_change()
    vol_std = ret.rolling(ma_n).std()

    ret_acum = close / close.shift(caida_n) - 1.0

    umbral_caida = -caida_k * vol_std

    tics_actual = volume
    tics_max_ventana = volume.rolling(caida_n).max()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_acum"] = ret_acum
    out["vol_std"] = vol_std
    out["umbral_caida"] = umbral_caida
    out["tics_actual"] = tics_actual
    out["tics_max_ventana"] = tics_max_ventana
    out["debajo_ma"] = close < ma
    out["agotamiento"] = tics_actual < tics_max_ventana
    return out


def generate_signals(df, ma_n, caida_n, caida_k, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, caida_n, caida_k, hold_max)

    cond_precio_bajo_ma = close < ind["ma"]
    cond_caida_fuerte = ind["ret_acum"] < ind["umbral_caida"]
    cond_agotamiento = ind["tics_actual"] < ind["tics_max_ventana"]

    señal_entrada = cond_precio_bajo_ma & cond_caida_fuerte & cond_agotamiento
    señal_entrada = señal_entrada.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if señal_entrada.iloc[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            cierre_actual = close.iloc[i]
            ma_actual = ind["ma"].iloc[i]
            sale_por_ma = (not pd.isna(ma_actual)) and (cierre_actual > ma_actual)
            sale_por_tiempo = barras_en_posicion >= hold_max
            if sale_por_ma or sale_por_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas