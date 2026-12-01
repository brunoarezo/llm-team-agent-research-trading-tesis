import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (40, 300, "int"),
    "pct_bajo": (5.0, 30.0, "float"),
    "hold_max": (5, 100, "int"),
    "pct_salida": (40.0, 60.0, "float"),
}


def _spread_pct_rank(spread: pd.Series, lookback_bars: int) -> pd.Series:
    # Percentil (0-100) del valor actual del spread dentro de su propia
    # ventana móvil de 'lookback_bars' observaciones cerradas (incluye la actual).
    def _rank_last(x):
        n = len(x)
        if n < 2:
            return np.nan
        last = x[-1]
        return 100.0 * (np.sum(x <= last) - 1) / (n - 1)

    return spread.rolling(window=lookback_bars, min_periods=lookback_bars).apply(
        _rank_last, raw=True
    )


def indicators(df_a, df_b, lookback_bars, pct_bajo, hold_max, pct_salida):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).reindex(close_a.index)

    pct_rank = _spread_pct_rank(spread, lookback_bars)

    umbral_alto = 100.0 - pct_bajo

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["pct_rank"] = pct_rank
    out["umbral_bajo"] = pct_bajo
    out["umbral_alto"] = umbral_alto
    out["mediana"] = 50.0
    out["pct_salida"] = pct_salida

    return out


def generate_signals(df_a, df_b, lookback_bars, pct_bajo, hold_max, pct_salida):
    ind = indicators(df_a, df_b, lookback_bars, pct_bajo, hold_max, pct_salida)
    pct_rank = ind["pct_rank"]

    umbral_alto = 100.0 - pct_bajo

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = pct_rank.notna()

    # Entrada en largo del spread: percentil por debajo del umbral bajo (spread barato).
    cond_entrada_largo = valid & (pct_rank <= pct_bajo)
    # Entrada en corto del spread: percentil por encima del umbral alto (spread caro).
    cond_entrada_corto = valid & (pct_rank >= umbral_alto)

    # Exclusividad garantizada por construcción: pct_bajo < umbral_alto siempre
    # (pct_bajo < 50 por rango de PARAM_SPACE), por lo que ambas condiciones
    # nunca pueden ser verdaderas a la vez.

    # Salida por reversión hacia la mediana de la ventana.
    salida_largo_mediana = valid & (pct_rank >= pct_salida)
    salida_corto_mediana = valid & (pct_rank <= (100.0 - pct_salida))

    pos_actual = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    cel_arr = cond_entrada_largo.to_numpy()
    cec_arr = cond_entrada_corto.to_numpy()
    slm_arr = salida_largo_mediana.to_numpy()
    scm_arr = salida_corto_mediana.to_numpy()

    for i in range(n):
        if pos_actual == 1:
            barras_en_pos += 1
            if slm_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                pos_actual = 0
                barras_en_pos = 0
        elif pos_actual == -1:
            barras_en_pos += 1
            if scm_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                pos_actual = 0
                barras_en_pos = 0

        if pos_actual == 0:
            if cel_arr[i]:
                entradas_largo_arr[i] = True
                pos_actual = 1
                barras_en_pos = 0
            elif cec_arr[i]:
                entradas_corto_arr[i] = True
                pos_actual = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto