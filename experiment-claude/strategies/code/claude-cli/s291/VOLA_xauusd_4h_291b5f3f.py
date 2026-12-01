import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (5, 30, "int"),
    "mult_rango": (1.2, 3.0, "float"),
    "cuartil_cierre": (0.15, 0.45, "float"),
    "mult_volumen": (0.8, 2.0, "float"),
    "barras_salida": (2, 20, "int"),
}


def indicators(df, atr_periodo, mult_rango, cuartil_cierre, mult_volumen, barras_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_periodo).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    pos_en_rango = (close - low) / bar_range.replace(0, np.nan)

    vol_media = volume.rolling(atr_periodo).mean().shift(1)
    vol_ratio = volume / vol_media

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["pos_en_rango"] = pos_en_rango
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["high_entrada"] = high

    return out


def generate_signals(df, atr_periodo, mult_rango, cuartil_cierre, mult_volumen, barras_salida):
    ind = indicators(df, atr_periodo, mult_rango, cuartil_cierre, mult_volumen, barras_salida)

    rango_extremo = ind["range_ratio"] > mult_rango
    cierre_en_minimo = ind["pos_en_rango"] <= cuartil_cierre
    volumen_alto = ind["vol_ratio"] > mult_volumen

    entries = (rango_extremo & cierre_en_minimo & volumen_alto).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    high_vals = ind["high_entrada"].values
    close_vals = df["close"].values

    for i in entry_idx:
        objetivo = high_vals[i]
        limite = min(i + barras_salida, n - 1)
        salida_asignada = limite
        for j in range(i + 1, limite + 1):
            if close_vals[j] > objetivo:
                salida_asignada = j
                break
        exits.iloc[salida_asignada] = True

    return entries, exits