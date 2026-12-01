import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_larga": (100, 1000, "int"),
    "p_extremo": (0.05, 0.30, "float"),
    "n_confirm": (1, 10, "int"),
    "hold_bars": (5, 150, "int"),
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, n_larga, p_extremo, n_confirm, hold_bars):
    a, b, idx = _alinear(df_a, df_b)

    ratio = a["close"] / b["close"]

    # Ancla: mediana móvil larga (no se adapta a la dislocación, solo al nivel de fondo)
    ratio_mediana = ratio.rolling(n_larga).median()

    # Banda de rango: percentiles extremos sobre la distribución de n_larga barras cerradas
    q_bajo = ratio.rolling(n_larga).quantile(p_extremo)
    q_alto = ratio.rolling(n_larga).quantile(1.0 - p_extremo)

    # Condiciones puntuales de estar fuera de banda (causales, sin mirar al futuro)
    fuera_bajo = ratio < q_bajo
    fuera_alto = ratio > q_alto

    # Persistencia: cuántas de las últimas n_confirm barras (incluida la actual)
    # están fuera de banda, para exigir que el desplazamiento no sea un tic aislado
    persist_bajo = fuera_bajo.rolling(n_confirm).sum()
    persist_alto = fuera_alto.rolling(n_confirm).sum()

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["ratio_mediana"] = ratio_mediana
    out["q_bajo"] = q_bajo
    out["q_alto"] = q_alto
    out["fuera_bajo"] = fuera_bajo
    out["fuera_alto"] = fuera_alto
    out["persist_bajo"] = persist_bajo
    out["persist_alto"] = persist_alto
    return out


def generate_signals(df_a, df_b, n_larga, p_extremo, n_confirm, hold_bars):
    ind = indicators(df_a, df_b, n_larga, p_extremo, n_confirm, hold_bars)
    idx = ind.index
    n = len(idx)

    ratio = ind["ratio"].to_numpy()
    mediana = ind["ratio_mediana"].to_numpy()
    persist_bajo = ind["persist_bajo"].to_numpy()
    persist_alto = ind["persist_alto"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Máquina de estados secuencial: en cada barra solo se usa información
    # hasta esa barra (inclusive), nunca posterior. position: 0 flat, 1 largo spread, -1 corto spread.
    position = 0
    entry_i = -1

    for i in range(n):
        r = ratio[i]
        m = mediana[i]
        pb = persist_bajo[i]
        pa = persist_alto[i]

        if np.isnan(r) or np.isnan(m) or np.isnan(pb) or np.isnan(pa):
            continue

        cond_entrada_larga = pb >= n_confirm
        cond_entrada_corta = pa >= n_confirm

        if position == 0:
            if cond_entrada_larga and not cond_entrada_corta:
                entradas_largo[i] = True
                position = 1
                entry_i = i
            elif cond_entrada_corta and not cond_entrada_larga:
                entradas_corto[i] = True
                position = -1
                entry_i = i
        elif position == 1:
            barras_en_pos = i - entry_i
            if (r >= m) or (barras_en_pos >= hold_bars):
                salidas_largo[i] = True
                position = 0
                entry_i = -1
        elif position == -1:
            barras_en_pos = i - entry_i
            if (r <= m) or (barras_en_pos >= hold_bars):
                salidas_corto[i] = True
                position = 0
                entry_i = -1

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto