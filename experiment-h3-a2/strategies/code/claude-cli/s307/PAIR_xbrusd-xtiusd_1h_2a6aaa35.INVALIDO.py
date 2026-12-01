import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 120, "int"),
    "atr_n": (5, 50, "int"),
    "k": (0.5, 4.0, "float"),
    "exit_frac": (0.05, 0.6, "float"),
    "hold_max": (4, 96, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df_a, df_b, ma_n, atr_n, k, exit_frac, hold_max):
    d = df_a["close"] - df_b["close"]
    media = d.rolling(ma_n, min_periods=ma_n).mean()
    atr_a = _atr(df_a, atr_n)
    atr_b = _atr(df_b, atr_n)
    a = atr_a + atr_b
    dist = d - media
    umbral = k * a

    out = pd.DataFrame(index=d.index)
    out["d"] = d
    out["media"] = media
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["a"] = a
    out["dist"] = dist
    out["umbral"] = umbral
    out["exit_umbral"] = exit_frac * umbral
    return out


def generate_signals(df_a, df_b, ma_n, atr_n, k, exit_frac, hold_max):
    ind = indicators(df_a, df_b, ma_n, atr_n, k, exit_frac, hold_max)
    dist = ind["dist"]
    umbral = ind["umbral"]
    exit_umbral = ind["exit_umbral"]

    valid = dist.notna() & umbral.notna() & (umbral > 0)

    entradas_largo = valid & (dist < -umbral)
    entradas_corto = valid & (dist > umbral)

    dentro_centro = valid & (dist.abs() < exit_umbral)

    n = len(dist)
    index = dist.index
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    dentro_centro_arr = dentro_centro.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if dentro_centro_arr[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if dentro_centro_arr[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0
        else:
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False

    entradas_largo_final = pd.Series(entradas_largo_arr, index=index)
    entradas_corto_final = pd.Series(entradas_corto_arr, index=index)
    salidas_largo_final = pd.Series(salidas_largo, index=index)
    salidas_corto_final = pd.Series(salidas_corto, index=index)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )