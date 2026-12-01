import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 80, "int"),
    "n_salida": (10, 40, "int"),
    "n_filtro": (20, 100, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las n_entrada barras ANTERIORES (excluida la actual)
    donchian_alto = high.rolling(window=n_entrada, min_periods=n_entrada).max().shift(1)

    # Mínimo de las n_salida barras ANTERIORES (excluida la actual)
    donchian_bajo = low.rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    # Media móvil simple sobre cierres ya materializados (incluye el cierre actual)
    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    out = pd.DataFrame(
        {
            "donchian_alto": donchian_alto,
            "donchian_bajo": donchian_bajo,
            "sma_filtro": sma_filtro,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada=n_entrada, n_salida=n_salida, n_filtro=n_filtro)

    close = df["close"]

    ruptura_alta = close > ind["donchian_alto"]
    por_encima_filtro = close > ind["sma_filtro"]

    ruptura_baja = close < ind["donchian_bajo"]
    por_debajo_filtro = close < ind["sma_filtro"]

    entries = (ruptura_alta & por_encima_filtro).fillna(False)
    exits = (ruptura_baja | por_debajo_filtro).fillna(False)

    return entries, exits