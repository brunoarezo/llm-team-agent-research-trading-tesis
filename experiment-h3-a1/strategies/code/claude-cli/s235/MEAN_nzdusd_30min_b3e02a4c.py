import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (18, 23, "int"),
    "ventana_horas": (2, 6, "int"),
    "n_barras": (10, 40, "int"),
    "pos_max": (0.10, 0.40, "float"),
    "hold_max": (5, 30, "int"),
}


def _ventana_utc(idx, hora_ini, ventana_horas):
    hora = idx.hour + idx.minute / 60.0
    fin = (hora_ini + ventana_horas) % 24
    if hora_ini < fin:
        return (hora >= hora_ini) & (hora < fin)
    else:
        return (hora >= hora_ini) | (hora < fin)


def indicators(df, hora_ini, ventana_horas, n_barras, pos_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    roll_low = low.shift(1).rolling(n_barras).min()
    roll_high = high.shift(1).rolling(n_barras).max()
    prev_close = close.shift(1)

    rango = roll_high - roll_low
    pos_percentil = (prev_close - roll_low) / rango.replace(0, np.nan)

    ret_3b = prev_close / close.shift(4) - 1.0

    media_movil = close.shift(1).rolling(n_barras).mean()

    en_ventana = _ventana_utc(df.index, hora_ini, ventana_horas)

    out = pd.DataFrame(index=df.index)
    out["pos_percentil"] = pos_percentil
    out["ret_3b"] = ret_3b
    out["media_movil"] = media_movil
    out["en_ventana"] = en_ventana.astype(float)
    out["roll_low"] = roll_low
    out["roll_high"] = roll_high
    return out


def generate_signals(df, hora_ini, ventana_horas, n_barras, pos_max, hold_max):
    ind = indicators(df, hora_ini, ventana_horas, n_barras, pos_max, hold_max)
    close = df["close"]

    cond_ventana = ind["en_ventana"] > 0.5
    cond_percentil = ind["pos_percentil"] < pos_max
    cond_momentum = ind["ret_3b"] < 0.0

    entries_raw = cond_ventana & cond_percentil & cond_momentum
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    media_arr = ind["media_movil"].to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            media_actual = media_arr[i]
            recupero = (not math.isnan(media_actual)) and (close_arr[i] > media_actual)
            if recupero or barras_en_pos >= hold_max:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if i > 0 and entries_arr[i - 1]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0

    return entries, exits