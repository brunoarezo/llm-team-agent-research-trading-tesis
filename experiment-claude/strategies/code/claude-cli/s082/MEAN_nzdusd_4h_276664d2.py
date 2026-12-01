import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "max_vol": (1.2, 4.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, ventana, k_banda, max_vol, hold_max):
    close = df["close"]

    media = close.rolling(ventana).mean()
    desviacion = close.rolling(ventana).std()

    banda_inferior = media - k_banda * desviacion

    vol_mediana = desviacion.rolling(3 * ventana).median()
    ratio_vol = desviacion / vol_mediana

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["vol_mediana"] = vol_mediana
    out["ratio_vol"] = ratio_vol
    return out


def generate_signals(df, ventana, k_banda, max_vol, hold_max):
    close = df["close"]
    ind = indicators(df, ventana, k_banda, max_vol, hold_max)

    debajo_banda = close < ind["banda_inferior"]
    estabilizando = close > close.shift(1)
    vol_ok = ind["ratio_vol"] <= max_vol

    entries = (debajo_banda & estabilizando & vol_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        if en_posicion:
            objetivo_alcanzado = close.iloc[i] >= ind["media"].iloc[i] if not pd.isna(ind["media"].iloc[i]) else False
            tiempo_agotado = (i - barra_entrada) >= hold_max
            if objetivo_alcanzado or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
        elif entries.iloc[i]:
            en_posicion = True
            barra_entrada = i

    return entries, exits