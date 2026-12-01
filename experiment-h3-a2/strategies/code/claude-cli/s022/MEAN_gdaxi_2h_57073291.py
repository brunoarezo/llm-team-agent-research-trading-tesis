import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "pct_bajo": (0.05, 0.35, "float"),
    "n_rachas": (2, 6, "int"),
    "n_media": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_rango, pct_bajo, n_rachas, n_media, hold_max):
    close = df["close"]

    roll_max = close.rolling(n_rango, min_periods=n_rango).max()
    roll_min = close.rolling(n_rango, min_periods=n_rango).min()
    rango = roll_max - roll_min

    pos_canal = (close - roll_min) / rango.replace(0, np.nan)

    down_step = (close < close.shift(1)).astype(int)
    bloque = (down_step == 0).cumsum()
    racha_bajista = down_step.groupby(bloque).cumsum()

    sma_media = close.rolling(n_media, min_periods=n_media).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["rango"] = rango
    out["pos_canal"] = pos_canal
    out["racha_bajista"] = racha_bajista
    out["sma_media"] = sma_media
    return out


def generate_signals(df, n_rango, pct_bajo, n_rachas, n_media, hold_max):
    ind = indicators(df, n_rango, pct_bajo, n_rachas, n_media, hold_max)
    close = df["close"]

    cond_extremo = ind["pos_canal"] < pct_bajo
    cond_racha = ind["racha_bajista"] >= n_rachas

    entries_raw = (cond_extremo & cond_racha).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    close_vals = close.values
    sma_vals = ind["sma_media"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not en_posicion:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            sma_i = sma_vals[i]
            salir_por_media = (not np.isnan(sma_i)) and (close_vals[i] > sma_i)
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_media or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0

    return entries, exits