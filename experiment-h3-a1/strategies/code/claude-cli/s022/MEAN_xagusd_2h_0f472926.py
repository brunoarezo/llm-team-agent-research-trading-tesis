import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (10, 30, "int"),
    "pct_rango": (0.05, 0.45, "float"),
    "k_barras": (3, 15, "int"),
    "hold_max": (5, 40, "int"),
    "exit_ma_periodo": (5, 25, "int"),
}


def indicators(df, n_barras, pct_rango, k_barras, hold_max, exit_ma_periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de las ultimas n_barras EXCLUYENDO la barra en curso: se
    # desplaza high/low un periodo antes de aplicar la ventana movil.
    rolling_max = high.shift(1).rolling(window=n_barras, min_periods=n_barras).max()
    rolling_min = low.shift(1).rolling(window=n_barras, min_periods=n_barras).min()
    rango = rolling_max - rolling_min

    # Umbral de entrada: parte baja del rango, a pct_rango del minimo.
    umbral_precio = rolling_min + pct_rango * rango

    # Retorno acumulado de las ultimas k_barras (extension bajista sostenida).
    retorno_k = close / close.shift(k_barras) - 1.0

    # Media movil de referencia para la salida por retorno al centro del rango.
    exit_ma = close.rolling(window=exit_ma_periodo, min_periods=exit_ma_periodo).mean()

    out = pd.DataFrame(
        {
            "rolling_max": rolling_max,
            "rolling_min": rolling_min,
            "rango": rango,
            "umbral_precio": umbral_precio,
            "retorno_k": retorno_k,
            "exit_ma": exit_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_barras, pct_rango, k_barras, hold_max, exit_ma_periodo):
    ind = indicators(df, n_barras, pct_rango, k_barras, hold_max, exit_ma_periodo)
    close = df["close"]

    cond_rango = close < ind["umbral_precio"]
    cond_momentum = ind["retorno_k"] < 0.0
    entries = (cond_rango & cond_momentum).fillna(False).astype(bool)

    # Salida 1: el cierre recupera la media movil de referencia (centro del rango).
    exits_ma = (close > ind["exit_ma"]).fillna(False)

    # Salida 2: han pasado hold_max barras desde la entrada (solo usa datos
    # pasados: el desplazamiento positivo mira hacia atras en el tiempo).
    exits_hold = entries.shift(hold_max, fill_value=False).astype(bool)

    exits = (exits_ma | exits_hold).fillna(False).astype(bool)

    return entries, exits