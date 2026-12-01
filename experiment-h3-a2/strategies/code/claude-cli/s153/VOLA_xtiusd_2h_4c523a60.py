import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "n_imp": (3, 20, "int"),
    "hold_bars": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_n, exp_mult, n_imp, hold_bars):
    true_range = _true_range(df)

    # ATR calculado "hasta dos barras atrás": excluye la barra previa y la
    # actual del propio promedio, para no comparar el TR contra un ATR que
    # ya lo incorpora.
    atr_ref = true_range.rolling(atr_n).mean().shift(2)

    # Expansión de rango: cuánto excede el TR de la barra previa a su ATR
    # de referencia.
    range_expansion = true_range / atr_ref

    # Impulso bajista: variación del cierre respecto a n_imp barras atrás.
    impulse = df["close"] - df["close"].shift(n_imp)

    # Posición del cierre dentro del rango propio de la barra (0 = mínimo,
    # 1 = máximo).
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / bar_range

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr_ref": atr_ref,
            "range_expansion": range_expansion,
            "impulse": impulse,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, exp_mult, n_imp, hold_bars):
    ind = indicators(df, atr_n, exp_mult, n_imp, hold_bars)

    expansion_agotada = ind["range_expansion"] > exp_mult
    impulso_bajista = ind["impulse"] < 0
    cierre_tercio_inferior = ind["close_position"] <= (1.0 / 3.0)

    señal_barra_previa = (
        expansion_agotada & impulso_bajista & cierre_tercio_inferior
    ).fillna(False)

    # La señal se detecta con la barra previa ya cerrada; la entrada ocurre
    # en la apertura de la barra siguiente.
    entries = señal_barra_previa.shift(1).fillna(False)

    # Salida por tiempo fijo: hold_bars barras después de cada entrada.
    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits