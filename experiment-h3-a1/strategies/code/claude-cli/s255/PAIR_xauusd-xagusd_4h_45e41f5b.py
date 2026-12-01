import pandas as pd
import numpy as np


PARAM_SPACE = {
    "lookback_largo": (150, 1200, "int"),
    "pct_umbral": (5.0, 25.0, "float"),
    "pct_salida": (20.0, 45.0, "float"),
    "rango_min": (0.02, 0.40, "float"),
    "hold_max": (10, 250, "int"),
}


def _percentil_actual_vs_pasado(ventana):
    # ventana trae [r(t-lookback), ..., r(t-1), r(t)]; el ultimo valor es el actual.
    historico = ventana[:-1]
    actual = ventana[-1]
    n = historico.size
    if n < 1:
        return np.nan
    menores = np.sum(historico < actual)
    iguales = np.sum(historico == actual)
    return 100.0 * (menores + 0.5 * iguales) / n


def indicators(df_a, df_b, lookback_largo, pct_umbral, pct_salida, rango_min, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    r = np.log(close_a) - np.log(close_b)

    ventana_pct = lookback_largo + 1
    percentil = r.rolling(window=ventana_pct, min_periods=ventana_pct).apply(
        _percentil_actual_vs_pasado, raw=True
    )

    r_pasado = r.shift(1)
    max_pasado = r_pasado.rolling(window=lookback_largo, min_periods=lookback_largo).max()
    min_pasado = r_pasado.rolling(window=lookback_largo, min_periods=lookback_largo).min()
    rango_ventana = max_pasado - min_pasado

    out = pd.DataFrame(index=idx)
    out["ratio_log"] = r
    out["percentil"] = percentil
    out["rango_ventana"] = rango_ventana
    return out


def generate_signals(df_a, df_b, lookback_largo, pct_umbral, pct_salida, rango_min, hold_max):
    ind = indicators(df_a, df_b, lookback_largo, pct_umbral, pct_salida, rango_min, hold_max)
    idx = ind.index

    percentil = ind["percentil"]
    rango_ventana = ind["rango_ventana"]

    rango_ok = (rango_ventana > rango_min).fillna(False)
    barato = ((percentil < pct_umbral) & rango_ok).fillna(False).to_numpy()
    caro = ((percentil > (100.0 - pct_umbral)) & rango_ok).fillna(False).to_numpy()
    zona_central = (
        (percentil > pct_salida) & (percentil < (100.0 - pct_salida))
    ).fillna(False).to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entrada_i = -1

    for i in range(n):
        if pos == 1:
            forzado = (i - entrada_i) >= hold_max
            if zona_central[i] or forzado:
                salidas_largo[i] = True
                pos = 0
                entrada_i = -1
            continue

        if pos == -1:
            forzado = (i - entrada_i) >= hold_max
            if zona_central[i] or forzado:
                salidas_corto[i] = True
                pos = 0
                entrada_i = -1
            continue

        # pos == 0 (plano): solo aqui se evalua una entrada nueva
        if barato[i]:
            entradas_largo[i] = True
            pos = 1
            entrada_i = i
        elif caro[i]:
            entradas_corto[i] = True
            pos = -1
            entrada_i = i

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto