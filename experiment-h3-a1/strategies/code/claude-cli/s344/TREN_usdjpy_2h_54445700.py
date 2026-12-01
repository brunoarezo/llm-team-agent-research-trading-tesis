import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_corta": (5, 30, "int"),
    "ventana_larga": (30, 120, "int"),
    "atr_ventana": (7, 30, "int"),
    "atr_mediana_ventana": (50, 150, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ventana_corta, ventana_larga, atr_ventana, atr_mediana_ventana, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_corta = close.rolling(window=ventana_corta, min_periods=ventana_corta).mean()
    sma_larga = close.rolling(window=ventana_larga, min_periods=ventana_larga).mean()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_ventana, min_periods=atr_ventana).mean()
    atr_mediana = atr.rolling(window=atr_mediana_ventana, min_periods=atr_mediana_ventana).median()

    out = pd.DataFrame(index=df.index)
    out["sma_corta"] = sma_corta
    out["sma_larga"] = sma_larga
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["rango_expandido"] = (atr > atr_mediana).astype(float)

    return out


def generate_signals(df, ventana_corta, ventana_larga, atr_ventana, atr_mediana_ventana, hold_max):
    ind = indicators(df, ventana_corta, ventana_larga, atr_ventana, atr_mediana_ventana, hold_max)

    close = df["close"]
    sma_corta = ind["sma_corta"]
    sma_larga = ind["sma_larga"]

    rango_expandido_prev = ind["rango_expandido"].shift(1).fillna(0).astype(bool)

    cond_tendencia = (close > sma_larga) & (sma_corta > sma_larga)
    entries_raw = cond_tendencia & rango_expandido_prev
    entries_raw = entries_raw.fillna(False)

    exit_cruce = (close < sma_corta).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_vals = entries_raw.to_numpy()
    exit_vals = exit_cruce.to_numpy()
    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not en_posicion:
            if entries_vals[i]:
                entries_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if exit_vals[i] or barras_en_posicion >= hold_max:
                exits_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits