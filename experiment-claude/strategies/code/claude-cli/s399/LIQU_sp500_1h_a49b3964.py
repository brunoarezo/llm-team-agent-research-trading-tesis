import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caidas": (2, 8, "int"),
    "frac_cola": (0.2, 0.8, "float"),
    "sma_ref": (10, 60, "int"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, n_caidas, frac_cola, sma_ref, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    down_streak = (close < close.shift(1)).astype(int)
    racha = down_streak.groupby((down_streak != down_streak.shift(1)).cumsum()).cumsum()
    racha = racha.where(down_streak == 1, 0)

    rng = (high - low).replace(0, np.nan)
    cola_inferior = (close - low) / rng
    cola_inferior = cola_inferior.fillna(0.0)

    sma = close.rolling(sma_ref, min_periods=sma_ref).mean()

    out = pd.DataFrame(index=df.index)
    out["racha_bajista"] = racha
    out["frac_cola_inferior"] = cola_inferior
    out["sma_ref"] = sma
    out["dist_a_sma"] = close - sma
    return out


def generate_signals(df, n_caidas, frac_cola, sma_ref, hold_max):
    close = df["close"]
    ind = indicators(df, n_caidas, frac_cola, sma_ref, hold_max)

    cond_racha = ind["racha_bajista"] >= n_caidas
    cond_cola = ind["frac_cola_inferior"] > frac_cola
    cond_bajo_sma = close < ind["sma_ref"]

    entries = (cond_racha & cond_cola & cond_bajo_sma).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salir_por_sma = close.iloc[i] > ind["sma_ref"].iloc[i] if not pd.isna(ind["sma_ref"].iloc[i]) else False
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_sma or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if entries.iloc[i]:
                en_posicion = True
                barras_en_pos = 0

    entries = entries & ~entries.shift(1, fill_value=False)
    return entries, exits