import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (10, 40, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "pct_cierre": (0.1, 0.5, "float"),
    "ventana_tendencia": (80, 420, "int"),
    "hold_max": (3, 12, "int"),
}


def indicators(df, ventana_media, k_banda, pct_cierre, ventana_tendencia, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(ventana_media).mean()
    ret = close.pct_change()
    sigma = ret.rolling(ventana_media).std()

    banda_inferior = media * (1 - k_banda * sigma)

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    tendencia = close.rolling(ventana_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["sigma"] = sigma
    out["banda_inferior"] = banda_inferior
    out["pos_en_rango"] = pos_en_rango
    out["tendencia"] = tendencia
    out["desviacion"] = close - media
    return out


def generate_signals(df, ventana_media, k_banda, pct_cierre, ventana_tendencia, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_media, k_banda, pct_cierre, ventana_tendencia, hold_max)

    cond_desviacion = close < ind["banda_inferior"]
    cond_rechazo_minimo = ind["pos_en_rango"] <= pct_cierre
    cond_tendencia = close > ind["tendencia"]

    señal_entrada = cond_desviacion & cond_rechazo_minimo & cond_tendencia
    señal_entrada = señal_entrada.fillna(False)

    cond_reversion = close > ind["media"]
    cond_reversion = cond_reversion.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    señal_entrada_arr = señal_entrada.to_numpy()
    cond_reversion_arr = cond_reversion.to_numpy()

    for i in range(n):
        if not en_posicion:
            if señal_entrada_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if cond_reversion_arr[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits