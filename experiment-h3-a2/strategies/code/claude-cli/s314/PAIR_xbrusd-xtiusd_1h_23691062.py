import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent": (60, 400, "int"),
    "vent_atr": (5, 40, "int"),
    "pct_bajo": (5, 30, "float"),
    "mult_atr": (1.0, 2.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def _rolling_percentile(s, window):
    def pct_rank(x):
        last = x[-1]
        return 100.0 * (x <= last).sum() / len(x)
    return s.rolling(window, min_periods=window).apply(pct_rank, raw=True)


def indicators(df_a, df_b, vent, vent_atr, pct_bajo, mult_atr, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    d = np.log(a["close"]) - np.log(b["close"])

    pct_d = _rolling_percentile(d, vent)

    atr_a = _true_range(a).rolling(vent_atr, min_periods=vent_atr).mean()
    atr_b = _true_range(b).rolling(vent_atr, min_periods=vent_atr).mean()

    atr_a_media = atr_a.rolling(vent, min_periods=vent).mean()
    atr_b_media = atr_b.rolling(vent, min_periods=vent).mean()

    expansion_a = atr_a > (mult_atr * atr_a_media)
    expansion_b = atr_b > (mult_atr * atr_b_media)
    expansion = expansion_a | expansion_b

    out = pd.DataFrame(index=idx)
    out["d"] = d
    out["pct_d"] = pct_d
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["atr_a_media"] = atr_a_media
    out["atr_b_media"] = atr_b_media
    out["expansion"] = expansion
    return out


def generate_signals(df_a, df_b, vent, vent_atr, pct_bajo, mult_atr, hold_max):
    ind = indicators(df_a, df_b, vent, vent_atr, pct_bajo, mult_atr, hold_max)
    idx = ind.index

    pct_d = ind["pct_d"]
    expansion = ind["expansion"]

    valid = pct_d.notna() & expansion.notna()

    barato = valid & (pct_d <= pct_bajo) & (~expansion)
    caro = valid & (pct_d >= (100 - pct_bajo)) & (~expansion)

    cruce_mediana_arriba = valid & (pct_d >= 50) & (pct_d.shift(1) < 50)
    cruce_mediana_abajo = valid & (pct_d <= 50) & (pct_d.shift(1) > 50)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()
    cruce_arriba_arr = cruce_mediana_arriba.to_numpy()
    cruce_abajo_arr = cruce_mediana_abajo.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if barato_arr[i]:
                posicion = 1
                barras_en_pos = 1
                ent_l[i] = True
            elif caro_arr[i]:
                posicion = -1
                barras_en_pos = 1
                ent_c[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if cruce_arriba_arr[i] or barras_en_pos > hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cruce_abajo_arr[i] or barras_en_pos > hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto