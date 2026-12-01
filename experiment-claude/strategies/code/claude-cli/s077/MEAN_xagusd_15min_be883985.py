import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (10, 60, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "max_rango": (1.2, 4.0, "float"),
    "hora_ini": (6, 12, "int"),
    "duracion": (6, 14, "int"),
}


def indicators(df, n_media, k_banda, max_rango, hora_ini, duracion):
    n_media = int(n_media)
    hora_ini = int(hora_ini)
    duracion = int(duracion)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(n_media).mean()
    retornos = close.pct_change()
    desviacion = retornos.rolling(n_media).std()
    banda_inferior = media * (1.0 - k_banda * desviacion)

    rango = high - low
    rango_medio = rango.rolling(n_media).mean()

    hora = df.index.hour + df.index.minute / 60.0
    hora_fin = (hora_ini + duracion) % 24
    if hora_ini <= hora_fin:
        en_sesion = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_sesion = (hora >= hora_ini) | (hora < hora_fin)
    en_sesion = pd.Series(en_sesion, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["en_sesion"] = en_sesion.astype(float)
    out["ultima_barra_sesion"] = (en_sesion & (~en_sesion.shift(-0).fillna(False))).astype(float)
    return out


def generate_signals(df, n_media, k_banda, max_rango, hora_ini, duracion):
    n_media = int(n_media)
    hora_ini = int(hora_ini)
    duracion = int(duracion)

    ind = indicators(df, n_media, k_banda, max_rango, hora_ini, duracion)
    close = df["close"]

    en_sesion = ind["en_sesion"] > 0.5
    # fin de sesion: la barra actual esta en sesion y la siguiente (futura) no se conoce,
    # por lo que se detecta el fin de sesion cuando la sesion actual difiere de la hora
    # del cierre respecto a la barra anterior no aplica hacia adelante; usamos solo
    # el indicador de sesion de la barra actual (informacion ya disponible al cierre).
    condicion_precio = close < ind["banda_inferior"]
    condicion_rango = ind["rango"] <= max_rango * ind["rango_medio"]

    valido = ind["media"].notna() & ind["desviacion"].notna() & ind["rango_medio"].notna()

    entries = condicion_precio & en_sesion & condicion_rango & valido
    entries = entries.fillna(False)

    exits = (close >= ind["media"]) | (~en_sesion)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits