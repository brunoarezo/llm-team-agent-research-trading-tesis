import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (30, 250, "int"),
    "s": (0.0, 0.08, "float"),
    "H": (10, 70, "int"),
}


def indicators(df, n, s, H):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    media = close.rolling(window=n, min_periods=n).mean()
    media_prev10 = media.shift(10)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    pendiente = (media - media_prev10) / (10 * atr14)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["atr14"] = atr14
    out["pendiente"] = pendiente
    return out


def generate_signals(df, n, s, H):
    close = df["close"]
    ind = indicators(df, n, s, H)
    media = ind["media"]
    pendiente = ind["pendiente"]

    hora_broker = df.index.hour
    es_medianoche = pd.Series(hora_broker == 0, index=df.index)

    cond_pendiente = pendiente >= s
    cond_precio = close > media
    cond_no_medianoche = ~es_medianoche

    entradas_crudas = cond_pendiente & cond_precio & cond_no_medianoche
    entradas_crudas = entradas_crudas.fillna(False)

    # Descarte estricto en medianoche (no se postpone)
    entradas = entradas_crudas & cond_no_medianoche

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    criterio_a_arr = (close < media).fillna(False).to_numpy()
    criterio_b_arr = (pendiente < 0.0).fillna(False).to_numpy()
    medianoche_arr = es_medianoche.to_numpy()
    entradas_arr = entradas.to_numpy()

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    salida_pendiente = False

    for i in range(n_bars):
        if en_posicion:
            barras_en_posicion += 1

            if salida_pendiente:
                if not medianoche_arr[i]:
                    exits_arr[i] = True
                    en_posicion = False
                    barras_en_posicion = 0
                    salida_pendiente = False
                    continue
                else:
                    continue

            cond_a = criterio_a_arr[i]
            cond_b = criterio_b_arr[i]
            cond_c = barras_en_posicion >= H

            if cond_a or cond_b or cond_c:
                if not medianoche_arr[i]:
                    exits_arr[i] = True
                    en_posicion = False
                    barras_en_posicion = 0
                else:
                    salida_pendiente = True
            continue

        if entradas_arr[i]:
            entries_arr[i] = True
            en_posicion = True
            barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits