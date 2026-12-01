import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (5, 20, "int"),
    "m_largo": (30, 80, "int"),
    "c_umbral": (0.3, 0.9, "float"),
    "t_trailing": (1.0, 4.0, "float"),
    "h_barras": (10, 40, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_corto, m_largo, c_umbral, t_trailing, h_barras):
    tr = _true_range(df)
    atr_corto = tr.rolling(window=n_corto, min_periods=n_corto).mean()
    atr_largo = tr.rolling(window=m_largo, min_periods=m_largo).mean()
    ratio = atr_corto / atr_largo

    # máximo de las N barras PREVIAS a la actual (excluye la barra en curso)
    max_previo_n = df["high"].rolling(window=n_corto, min_periods=n_corto).max().shift(1)

    compresion = (ratio < c_umbral).astype(float)
    ruptura = (df["close"] > max_previo_n).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_atr"] = ratio
    out["max_previo_n"] = max_previo_n
    out["compresion"] = compresion
    out["ruptura"] = ruptura
    return out


def generate_signals(df, n_corto, m_largo, c_umbral, t_trailing, h_barras):
    ind = indicators(df, n_corto, m_largo, c_umbral, t_trailing, h_barras)

    ratio_vals = ind["ratio_atr"].to_numpy()
    max_previo_vals = ind["max_previo_n"].to_numpy()
    atr_corto_vals = ind["atr_corto"].to_numpy()
    close_vals = df["close"].to_numpy()
    high_vals = df["high"].to_numpy()

    n = len(df)
    entries = [False] * n
    exits = [False] * n

    en_posicion = False
    barras_en_posicion = 0
    atr_entrada = np.nan
    max_desde_entrada = -np.inf

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if high_vals[i] > max_desde_entrada:
                max_desde_entrada = high_vals[i]

            stop_nivel = max_desde_entrada - t_trailing * atr_entrada
            salir = (close_vals[i] <= stop_nivel) or (barras_en_posicion >= h_barras)

            if salir:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                atr_entrada = np.nan
                max_desde_entrada = -np.inf
            continue

        if np.isnan(ratio_vals[i]) or np.isnan(max_previo_vals[i]) or np.isnan(atr_corto_vals[i]):
            continue

        condicion_compresion = ratio_vals[i] < c_umbral
        condicion_ruptura = close_vals[i] > max_previo_vals[i]

        if condicion_compresion and condicion_ruptura:
            entries[i] = True
            en_posicion = True
            barras_en_posicion = 0
            atr_entrada = atr_corto_vals[i]
            max_desde_entrada = high_vals[i]

    entradas = pd.Series(entries, index=df.index, dtype=bool)
    salidas = pd.Series(exits, index=df.index, dtype=bool)
    return entradas, salidas