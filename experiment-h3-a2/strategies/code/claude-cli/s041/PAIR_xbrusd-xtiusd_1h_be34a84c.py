import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_med": (20, 200, "int"),
    "n_atr": (5, 60, "int"),
    "k_entry": (1.0, 4.0, "float"),
    "k_stop": (3.0, 8.0, "float"),
}


def _spread_true_range(spread):
    prev = spread.shift(1)
    tr = pd.concat(
        [
            (spread - prev).abs(),
            (spread - spread).abs() * 0,
        ],
        axis=1,
    ).max(axis=1)
    # rango verdadero de una serie escalar: |actual - anterior| combinado
    # con el rango intrabarra no existe para un spread sintético, así que
    # se aproxima con el movimiento barra a barra y su magnitud acumulada
    # de dos barras para capturar reversiones bruscas.
    prev2 = spread.shift(2)
    tr2 = (spread - prev2).abs()
    tr_final = pd.concat([tr, tr2], axis=1).max(axis=1)
    return tr_final


def indicators(df_a, df_b, n_med, n_atr, k_entry, k_stop):
    n_med = int(n_med)
    n_atr = int(n_atr)

    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=n_med, min_periods=n_med).mean()
    desvio = spread - media

    true_range = _spread_true_range(spread)
    atr_spread = true_range.rolling(window=n_atr, min_periods=n_atr).mean()

    desvio_norm = desvio / atr_spread.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "true_range": true_range,
            "atr_spread": atr_spread,
            "desvio_norm": desvio_norm,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_med, n_atr, k_entry, k_stop):
    ind = indicators(df_a, df_b, n_med, n_atr, k_entry, k_stop)

    desvio = ind["desvio"]
    desvio_norm = ind["desvio_norm"]

    valid = desvio_norm.notna()

    desvio_prev = desvio.shift(1)
    cruce_alcista = (desvio_prev < 0) & (desvio >= 0)
    cruce_bajista = (desvio_prev > 0) & (desvio <= 0)

    entradas_largo = valid & (desvio_norm < -k_entry)
    entradas_corto = valid & (desvio_norm > k_entry)

    salidas_largo = valid & (cruce_alcista | (desvio_norm < -k_stop))
    salidas_corto = valid & (cruce_bajista | (desvio_norm > k_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # exclusividad estricta entre las cuatro señales en la misma barra
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto