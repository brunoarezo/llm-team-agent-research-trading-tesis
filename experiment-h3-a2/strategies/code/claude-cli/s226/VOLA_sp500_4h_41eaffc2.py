import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (2, 10, "int"),
    "n_largo": (10, 60, "int"),
    "ratio_max": (0.3, 0.9, "float"),
    "ratio_salida": (0.8, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_corto, n_largo, ratio_max, ratio_salida, hold_max):
    """
    Calcula la volatilidad realizada de corto y largo plazo (rango medio de
    barras cerradas) y su ratio, junto con la mediana histórica del ATR largo
    para detectar episodios de volatilidad alta que se están desactivando.

    Todo se calcula con ventanas móviles trailing (no centradas) y, en el
    caso de la mediana de fondo, desplazadas una barra hacia atrás para que
    solo use información estrictamente anterior a la barra evaluada.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    atr_corto = rango.rolling(window=n_corto, min_periods=n_corto).mean()
    atr_largo = rango.rolling(window=n_largo, min_periods=n_largo).mean()

    ratio = atr_corto / atr_largo

    # Mediana de fondo del atr_largo, calculada sobre las n_largo*2 barras
    # PREVIAS (shift(1) evita incluir la barra actual en su propia referencia).
    ventana_mediana = n_largo * 2
    atr_largo_median = (
        atr_largo.shift(1).rolling(window=ventana_mediana, min_periods=ventana_mediana).median()
    )

    close_prev = close.shift(1)
    close_up = close - close_prev

    out = pd.DataFrame(
        {
            "rango": rango,
            "atr_corto": atr_corto,
            "atr_largo": atr_largo,
            "ratio": ratio,
            "atr_largo_median": atr_largo_median,
            "close_up": close_up,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_corto, n_largo, ratio_max, ratio_salida, hold_max):
    ind = indicators(df, n_corto, n_largo, ratio_max, ratio_salida, hold_max)

    ratio = ind["ratio"]
    atr_largo = ind["atr_largo"]
    atr_largo_median = ind["atr_largo_median"]
    close_up = ind["close_up"]

    # Condición de entrada sobre barras ya cerradas: compresión de rango
    # respecto al fondo reciente, tras un episodio de volatilidad alta que
    # se desactiva, acompañada de recuperación de precio (no goteo).
    cond_compresion = ratio < ratio_max
    cond_vol_alta_previa = atr_largo > atr_largo_median
    cond_recuperacion = close_up > 0

    raw_entry = (cond_compresion & cond_vol_alta_previa & cond_recuperacion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ratio_vals = ratio.to_numpy()
    entry_vals = raw_entry.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            r = ratio_vals[i]
            expansion = (not np.isnan(r)) and (r > ratio_salida)
            if expansion or bars_in_trade >= hold_max:
                exits.iat[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits