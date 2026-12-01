import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (10, 60, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "mult_atr": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_media, k_desv, mult_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(n_media).mean()
    desv = close.rolling(n_media).std()
    banda_inferior = media - k_desv * desv

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    rango_actual = high - low

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["atr20"] = atr20
    out["rango_actual"] = rango_actual
    out["dist_a_banda"] = close - banda_inferior
    out["dist_a_media"] = close - media
    return out


def generate_signals(df, n_media, k_desv, mult_atr, hold_max):
    ind = indicators(df, n_media, k_desv, mult_atr, hold_max)
    close = df["close"]

    cond_sobreextendido = close < ind["banda_inferior"]
    cond_no_gap = ind["rango_actual"] <= mult_atr * ind["atr20"]

    entries_raw = cond_sobreextendido & cond_no_gap
    entries_raw = entries_raw.fillna(False)

    exit_media = close > ind["media"]
    exit_media = exit_media.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries_raw.to_numpy()
    exit_media_arr = exit_media.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_arr[i]:
                entries_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if exit_media_arr[i] or barras_en_posicion >= hold_max:
                exits_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits