import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (0, 6, "int"),
    "ancho_ventana": (2, 8, "int"),
    "ventana_banda": (10, 80, "int"),
    "n_desv": (1.0, 3.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, hora_inicio, ancho_ventana, ventana_banda, n_desv, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(ventana_banda, min_periods=ventana_banda).mean()
    desv = close.rolling(ventana_banda, min_periods=ventana_banda).std()
    banda_inferior = media - n_desv * desv

    rango = (high - low)
    mediana_rango = rango.rolling(ventana_banda, min_periods=ventana_banda).median()

    horas = df.index.hour
    hora_fin = (hora_inicio + ancho_ventana) % 24
    if hora_fin > hora_inicio:
        en_ventana = (horas >= hora_inicio) & (horas < hora_fin)
    else:
        en_ventana = (horas >= hora_inicio) | (horas < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df, hora_inicio, ancho_ventana, ventana_banda, n_desv, hold_max):
    ind = indicators(df, hora_inicio, ancho_ventana, ventana_banda, n_desv, hold_max)
    close = df["close"]

    cond_ventana = ind["en_ventana"]
    cond_desv_extrema = close < ind["banda_inferior"]
    cond_rango_brusco = ind["rango"] > factor_rango_fijo(ind["mediana_rango"])

    entries_raw = cond_ventana & cond_desv_extrema & cond_rango_brusco
    entries_raw = entries_raw.fillna(False)

    valid = ind["media"].notna() & ind["mediana_rango"].notna()
    entries_raw = entries_raw & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    media_arr = ind["media"].to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            cruce_media = (not np.isnan(media_arr[i])) and close_arr[i] > media_arr[i]
            tiempo_agotado = bars_in_position >= hold_max
            if cruce_media or tiempo_agotado:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits


def factor_rango_fijo(mediana_rango):
    # Factor fijo que define un desplazamiento brusco en libro fino:
    # el rango de la barra debe superar 1.5x la mediana reciente.
    return mediana_rango * 1.5