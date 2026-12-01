import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_n": (200, 800, "int"),
    "atr_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "salida_frac": (0.1, 0.6, "float"),
    "hold_max": (10, 150, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df_a, df_b, ancla_n, atr_n, k, salida_frac, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    diff = a["close"] - b["close"]
    nivel_lento = diff.rolling(ancla_n, min_periods=ancla_n).mean()
    x = diff - nivel_lento

    atr_a = _atr(a, atr_n)
    atr_b = _atr(b, atr_n)
    s = atr_a + atr_b

    umbral_entrada = k * s
    umbral_salida = salida_frac * k * s
    umbral_stop = 3.0 * k * s

    out = pd.DataFrame(index=idx)
    out["diff"] = diff
    out["nivel_lento"] = nivel_lento
    out["x"] = x
    out["s"] = s
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop
    return out


def generate_signals(df_a, df_b, ancla_n, atr_n, k, salida_frac, hold_max):
    ind = indicators(df_a, df_b, ancla_n, atr_n, k, salida_frac, hold_max)
    x = ind["x"]
    umbral_entrada = ind["umbral_entrada"]
    umbral_salida = ind["umbral_salida"]
    umbral_stop = ind["umbral_stop"]

    valid = x.notna() & umbral_entrada.notna()

    entradas_largo = valid & (x < -umbral_entrada)
    entradas_corto = valid & (x > umbral_entrada)

    ax = x.abs()
    salida_por_reversion = ax < umbral_salida
    salida_por_stop = ax > umbral_stop

    n = len(x)
    index = x.index
    en_largo_arr = np.zeros(n, dtype=bool)
    en_corto_arr = np.zeros(n, dtype=bool)
    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    ent_largo_v = entradas_largo.values
    ent_corto_v = entradas_corto.values
    sal_rev_v = salida_por_reversion.fillna(False).values
    sal_stop_v = salida_por_stop.fillna(False).values

    posicion = 0  # 0 = flat, 1 = largo, -1 = corto
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if sal_rev_v[i] or sal_stop_v[i] or barras_en_pos >= hold_max:
                sal_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if sal_rev_v[i] or sal_stop_v[i] or barras_en_pos >= hold_max:
                sal_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if ent_largo_v[i]:
                en_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ent_corto_v[i]:
                en_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo_final = pd.Series(en_largo_arr, index=index)
    salidas_largo_final = pd.Series(sal_largo_arr, index=index)
    entradas_corto_final = pd.Series(en_corto_arr, index=index)
    salidas_corto_final = pd.Series(sal_corto_arr, index=index)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final