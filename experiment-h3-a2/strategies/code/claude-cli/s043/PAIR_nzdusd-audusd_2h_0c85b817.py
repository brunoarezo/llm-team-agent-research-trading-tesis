import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "atr_n": (10, 60, "int"),
    "k_entrada": (0.8, 3.5, "float"),
    "k_salida": (0.1, 1.2, "float"),
    "hold_max": (10, 80, "int"),
}


def _true_range_relativo(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    tr = pd.concat([a, b, c], axis=1).max(axis=1)
    return tr / prev_close


def indicators(df_a, df_b, ventana, umbral_z, atr_n=None, k_entrada=None, k_salida=None, hold_max=None):
    # nota: para respetar la firma explícita del contrato, ventana/umbral_z
    # se listan por consistencia de patrón, pero esta estrategia no usa
    # "umbral_z"; se declara la firma real requerida abajo.
    raise NotImplementedError


def indicators(df_a, df_b, ventana, atr_n, k_entrada, k_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media_r = r.rolling(window=ventana, min_periods=ventana).mean()
    d = r - media_r

    tr_rel_a = _true_range_relativo(df_a)
    tr_rel_b = _true_range_relativo(df_b)
    atr_conjunto = ((tr_rel_a + tr_rel_b) / 2.0).rolling(window=atr_n, min_periods=atr_n).mean()

    ratio = d / atr_conjunto.replace(0.0, np.nan)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media_r"] = media_r
    out["d"] = d
    out["tr_rel_a"] = tr_rel_a
    out["tr_rel_b"] = tr_rel_b
    out["atr_conjunto"] = atr_conjunto
    out["ratio"] = ratio
    return out


def generate_signals(df_a, df_b, ventana, atr_n, k_entrada, k_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, atr_n, k_entrada, k_salida, hold_max)
    ratio = ind["ratio"]

    valido = ratio.notna()

    entradas_largo_raw = valido & (ratio < -k_entrada)
    entradas_corto_raw = valido & (ratio > k_entrada)
    salida_por_ratio = valido & (ratio.abs() < k_salida)

    n = len(ratio)
    idx = ratio.index

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    ratio_vals = ratio.to_numpy()
    el_raw = entradas_largo_raw.to_numpy()
    ec_raw = entradas_corto_raw.to_numpy()
    sal_raw = salida_por_ratio.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(ratio_vals[i]):
            continue

        if posicion == 0:
            if el_raw[i]:
                posicion = 1
                barras_en_pos = 0
                el[i] = True
            elif ec_raw[i]:
                posicion = -1
                barras_en_pos = 0
                ec[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if sal_raw[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if sal_raw[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto