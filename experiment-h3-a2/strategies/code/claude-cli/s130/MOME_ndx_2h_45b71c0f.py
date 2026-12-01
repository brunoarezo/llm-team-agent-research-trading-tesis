import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (10, 60, "int"),
    "ret_min": (0.0, 0.10, "float"),
    "n_salida": (5, 40, "int"),
    "n_stop": (5, 40, "int"),
}


def indicators(df, n_mom, ret_min, n_salida, n_stop):
    close = df["close"]
    low = df["low"]

    # Máximo móvil de los cierres de las últimas n_mom barras (incluye la barra actual,
    # solo usa información hasta t: no es lookahead)
    mom_max = close.rolling(window=n_mom, min_periods=n_mom).max()

    # Retorno acumulado sobre las últimas n_mom barras
    ret_acum = close / close.shift(n_mom) - 1.0

    # Media móvil de salida
    sma_salida = close.rolling(window=n_salida, min_periods=n_salida).mean()

    # Mínimo estructural de las n_stop barras PREVIAS (excluye la barra actual
    # mediante shift(1) antes del rolling, evitando cualquier fuga de información)
    stop_min = low.shift(1).rolling(window=n_stop, min_periods=n_stop).min()

    out = pd.DataFrame(
        {
            "close": close,
            "mom_max": mom_max,
            "ret_acum": ret_acum,
            "sma_salida": sma_salida,
            "stop_min": stop_min,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_mom, ret_min, n_salida, n_stop):
    ind = indicators(df, n_mom, ret_min, n_salida, n_stop)

    close = ind["close"]
    mom_max = ind["mom_max"]
    ret_acum = ind["ret_acum"]
    sma_salida = ind["sma_salida"]
    stop_min = ind["stop_min"]

    nuevo_maximo = close >= mom_max
    momentum_positivo = ret_acum > ret_min

    entries = (nuevo_maximo & momentum_positivo).fillna(False)

    perdida_media = close < sma_salida
    perdida_estructura = close < stop_min

    exits = (perdida_media | perdida_estructura).fillna(False)

    return entries, exits