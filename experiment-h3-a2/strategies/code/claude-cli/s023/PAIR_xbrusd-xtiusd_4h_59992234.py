import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vent": (60, 300, "int"),
    "pct_bajo": (3.0, 25.0, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, n_vent, pct_bajo, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)

    q_low_frac = pct_bajo / 100.0
    q_high_frac = 1.0 - q_low_frac

    roll = spread.rolling(window=n_vent, min_periods=n_vent)
    banda_baja = roll.quantile(q_low_frac)
    banda_alta = roll.quantile(q_high_frac)
    mediana = roll.median()

    out = pd.DataFrame(
        {
            "spread": spread,
            "banda_baja": banda_baja,
            "banda_alta": banda_alta,
            "mediana": mediana,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_vent, pct_bajo, hold_max):
    ind = indicators(df_a, df_b, n_vent, pct_bajo, hold_max)
    idx = ind.index
    n = len(idx)

    spread = ind["spread"]
    banda_baja = ind["banda_baja"]
    banda_alta = ind["banda_alta"]
    mediana = ind["mediana"]

    valid = banda_baja.notna() & banda_alta.notna() & mediana.notna()

    barato = valid & (spread < banda_baja)
    caro = valid & (spread > banda_alta)

    barato_prev = barato.shift(1).fillna(False)
    caro_prev = caro.shift(1).fillna(False)

    cruce_barato = (barato & (~barato_prev)).to_numpy()
    cruce_caro = (caro & (~caro_prev)).to_numpy()

    spread_vals = spread.to_numpy()
    mediana_vals = mediana.to_numpy()
    valid_vals = valid.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        salio_ahora = False

        if posicion == 1:
            barras_en_pos += 1
            vuelto_mediana = valid_vals[i] and (spread_vals[i] >= mediana_vals[i])
            tiempo_agotado = barras_en_pos >= hold_max
            if vuelto_mediana or tiempo_agotado:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                salio_ahora = True
        elif posicion == -1:
            barras_en_pos += 1
            vuelto_mediana = valid_vals[i] and (spread_vals[i] <= mediana_vals[i])
            tiempo_agotado = barras_en_pos >= hold_max
            if vuelto_mediana or tiempo_agotado:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                salio_ahora = True

        if posicion == 0 and not salio_ahora:
            if cruce_barato[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_caro[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto