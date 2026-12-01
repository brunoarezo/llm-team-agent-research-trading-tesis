import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "periodo": (10, 60, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "umbral_pendiente": (0.05, 2.0, "float"),
    "n_pendiente_div": (2, 6, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, periodo, k_desv, umbral_pendiente, n_pendiente_div, hold_max):
    close = df["close"]

    media = close.rolling(window=periodo, min_periods=periodo).mean()
    desv = close.rolling(window=periodo, min_periods=periodo).std()

    banda_inferior = media - k_desv * desv

    n_pendiente = max(2, periodo // n_pendiente_div)
    pendiente = (media - media.shift(n_pendiente)) / n_pendiente
    pendiente_pct = pendiente / close.shift(n_pendiente).replace(0, np.nan) * 100.0
    pendiente_abs = pendiente_pct.abs()

    distancia_z = (close - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["pendiente_pct"] = pendiente_pct
    out["pendiente_abs"] = pendiente_abs
    out["distancia_z"] = distancia_z
    return out


def generate_signals(df, periodo, k_desv, umbral_pendiente, n_pendiente_div, hold_max):
    ind = indicators(df, periodo, k_desv, umbral_pendiente, n_pendiente_div, hold_max)
    close = df["close"]

    cond_banda = close < ind["banda_inferior"]
    cond_plana = ind["pendiente_abs"] < umbral_pendiente
    cond_validos = ind["banda_inferior"].notna() & ind["pendiente_abs"].notna()

    entries_raw = (cond_banda & cond_plana & cond_validos).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    media_vals = ind["media"].values
    close_vals = close.values
    entries_raw_vals = entries_raw.values

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if entries_raw_vals[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            cruce_arriba = (
                not math.isnan(media_vals[i])
                and close_vals[i] > media_vals[i]
            )
            if cruce_arriba or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits