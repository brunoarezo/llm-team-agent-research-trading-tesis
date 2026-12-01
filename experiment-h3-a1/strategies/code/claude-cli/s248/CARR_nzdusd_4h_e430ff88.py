import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr_corto": (3, 15, "int"),
    "n_atr_largo": (15, 60, "int"),
    "q_contraccion": (0.4, 0.9, "float"),
    "m_ma": (10, 60, "int"),
    "h_barras": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr_corto, n_atr_largo, q_contraccion, m_ma, h_barras):
    tr = _true_range(df)

    atr_corto = tr.rolling(window=n_atr_corto, min_periods=n_atr_corto).mean()
    atr_largo = tr.rolling(window=n_atr_largo, min_periods=n_atr_largo).mean()

    ratio_contraccion = atr_corto / atr_largo

    ma = df["close"].rolling(window=m_ma, min_periods=m_ma).mean()
    medio = max(int(round(m_ma / 2)), 1)
    ma_pasada = ma.shift(medio)
    pendiente_ma = ma - ma_pasada

    out = pd.DataFrame(index=df.index)
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_contraccion"] = ratio_contraccion
    out["ma"] = ma
    out["pendiente_ma"] = pendiente_ma
    out["umbral_contraccion"] = q_contraccion
    return out


def generate_signals(df, n_atr_corto, n_atr_largo, q_contraccion, m_ma, h_barras):
    ind = indicators(df, n_atr_corto, n_atr_largo, q_contraccion, m_ma, h_barras)

    contraccion = ind["ratio_contraccion"] < q_contraccion
    sobre_ma = df["close"] > ind["ma"]
    ma_alcista = ind["pendiente_ma"] > 0

    condicion_entrada = contraccion & sobre_ma & ma_alcista
    condicion_entrada = condicion_entrada.fillna(False)

    entradas = condicion_entrada.shift(1)
    entradas = entradas.fillna(False).astype(bool)

    pierde_ma = (df["close"] < ind["ma"]).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(entradas.to_numpy())
    pierde_ma_arr = pierde_ma.to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in idx_entradas:
        limite = min(i + h_barras, n - 1)
        salida_fijada = False
        for j in range(i + 1, limite + 1):
            if pierde_ma_arr[j]:
                salidas_arr[j] = True
                salida_fijada = True
                break
        if not salida_fijada and limite > i:
            salidas_arr[limite] = True

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas