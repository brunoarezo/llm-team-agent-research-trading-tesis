import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (0, 23, "int"),
    "ancho_ventana": (2, 8, "int"),
    "k": (0.3, 2.5, "float"),
    "ventana_mediana": (100, 300, "int"),
    "ventana_std": (50, 150, "int"),
}


def indicators(df, hora_inicio, ancho_ventana, k, ventana_mediana, ventana_std):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    vol_mediana = volume.rolling(ventana_mediana, min_periods=ventana_mediana).median()
    ret_std = ret.rolling(ventana_std, min_periods=ventana_std).std()

    horas = df.index.hour
    hora_fin = (hora_inicio + ancho_ventana) % 24

    if hora_inicio < hora_fin:
        en_franja = (horas >= hora_inicio) & (horas < hora_fin)
    else:
        en_franja = (horas >= hora_inicio) | (horas < hora_fin)

    en_franja = pd.Series(en_franja, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["volumen_mediana_200"] = vol_mediana
    out["ret_std_100"] = ret_std
    out["en_franja_baja_actividad"] = en_franja
    out["umbral_adverso"] = -k * ret_std

    return out


def generate_signals(df, hora_inicio, ancho_ventana, k, ventana_mediana, ventana_std):
    ind = indicators(df, hora_inicio, ancho_ventana, k, ventana_mediana, ventana_std)

    volume = df["volume"]

    cond_franja = ind["en_franja_baja_actividad"]
    cond_libro_fino = volume < ind["volumen_mediana_200"]
    cond_adverso = ind["ret"] < ind["umbral_adverso"]

    raw_entry = (cond_franja & cond_libro_fino & cond_adverso).fillna(False)

    entries = raw_entry.shift(1)
    entries = entries.fillna(False).astype(bool)

    exits = pd.Series(False, index=df.index)

    return entries, exits