import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (60, 300, "int"),
    "n_corto": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "ret_min": (0.2, 1.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_largo, n_corto, atr_n, ret_min, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    media_larga = close.rolling(n_largo, min_periods=n_largo).mean()
    media_corta = close.rolling(n_corto, min_periods=n_corto).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    retroceso = media_corta - close
    retroceso_en_atr = retroceso / atr

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["media_corta"] = media_corta
    out["atr"] = atr
    out["retroceso"] = retroceso
    out["retroceso_en_atr"] = retroceso_en_atr
    return out


def generate_signals(df, n_largo, n_corto, atr_n, ret_min, hold_max):
    close = df["close"]
    ind = indicators(df, n_largo, n_corto, atr_n, ret_min, hold_max)

    media_larga = ind["media_larga"]
    media_corta = ind["media_corta"]
    atr = ind["atr"]
    retroceso = ind["retroceso"]

    estructura_alcista = close > media_larga
    retroceso_en_curso = close < media_corta
    retroceso_suficiente = retroceso >= (ret_min * atr)

    valid = media_larga.notna() & media_corta.notna() & atr.notna()

    entries_raw = estructura_alcista & retroceso_en_curso & retroceso_suficiente & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if bool(entries_raw.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            salida_por_media = close.iloc[i] > media_corta.iloc[i] if pd.notna(media_corta.iloc[i]) else False
            salida_por_tiempo = (i - entry_idx) >= hold_max
            if salida_por_media or salida_por_tiempo:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits