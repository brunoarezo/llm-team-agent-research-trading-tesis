import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_look": (5, 60, "int"),
    "k_entrada": (0.3, 3.0, "float"),
    "k_salida": (-1.5, 1.5, "float"),
    "p_min": (0.5, 0.9, "float"),
}


def indicators(df, n_look, k_entrada, k_salida, p_min):
    close = df["close"]

    # Retorno logarítmico de una barra, solo con datos ya cerrados.
    log_ret = np.log(close / close.shift(1))

    # Momentum acumulado de n_look barras (retorno simple, sin mirar al futuro).
    r = close / close.shift(n_look) - 1.0

    # Volatilidad realizada: desviación de retornos logarítmicos en la ventana.
    vol = log_ret.rolling(window=n_look, min_periods=n_look).std()

    # Score de momentum normalizado por volatilidad.
    vol_safe = vol.replace(0.0, np.nan)
    score = r / vol_safe

    # Persistencia de dirección: fracción de las últimas n_look barras con
    # retorno positivo (descarta tendencias creadas por una sola barra de choque).
    barra_positiva = (log_ret > 0).astype(float)
    persistencia = barra_positiva.rolling(window=n_look, min_periods=n_look).mean()

    # Media móvil de referencia para la salida por ruptura de tendencia.
    sma = close.rolling(window=n_look, min_periods=n_look).mean()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "r": r,
            "vol": vol,
            "score": score,
            "persistencia": persistencia,
            "sma": sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_look, k_entrada, k_salida, p_min):
    ind = indicators(df, n_look, k_entrada, k_salida, p_min)
    close = df["close"]

    score = ind["score"]
    persistencia = ind["persistencia"]
    sma = ind["sma"]

    entries = (score > k_entrada) & (persistencia > p_min)
    exits = (score < k_salida) | (close < sma)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits