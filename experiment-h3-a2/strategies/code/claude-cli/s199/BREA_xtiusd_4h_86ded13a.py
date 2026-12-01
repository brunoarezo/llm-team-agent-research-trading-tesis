import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_corto": (3, 15, "int"),
    "atr_largo": (15, 60, "int"),
    "ratio_compresion": (0.40, 0.95, "float"),
    "salida_n": (5, 30, "int"),
}

# Numero maximo de barras que se mantiene una posicion abierta (10 dias en 4h).
# No es un parametro libre: no afecta la forma de la señal de forma continua,
# solo actua como corte de tiempo de la logica de gestion de la salida.
HOLD_MAX = 60


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, donchian_n, atr_corto, atr_largo, ratio_compresion, salida_n):
    tr = _true_range(df)

    # Rango medio verdadero corto y largo, medidos con datos ESTRICTAMENTE
    # anteriores a la barra actual (shift(1)). Esto es clave: si se incluyera
    # la barra de ruptura en el calculo del ATR corto, la propia expansion de
    # rango de la ruptura infla atr_corto y hace que la condicion de
    # "compresion previa" (atr_corto/atr_largo < ratio_compresion) casi nunca
    # se cumpla justo cuando el breakout dispara -> señal que nunca aparece.
    # Al excluir la barra actual, la compresion se mide sobre el periodo que
    # PRECEDE a la ruptura, que es la tesis real de la estrategia.
    atr_corto_val = tr.rolling(atr_corto).mean().shift(1)
    atr_largo_val = tr.rolling(atr_largo).mean().shift(1)
    compresion_ratio = atr_corto_val / atr_largo_val

    # Canal de Donchian superior calculado con las donchian_n barras previas,
    # excluyendo la barra actual (shift(1)), para que el close de la barra
    # actual pueda efectivamente superarlo.
    donchian_upper = df["high"].rolling(donchian_n).max().shift(1)

    # Nivel de salida: minimo de las salida_n barras previas, excluyendo la
    # barra actual.
    donchian_lower_exit = df["low"].rolling(salida_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto_val
    out["atr_largo"] = atr_largo_val
    out["compresion_ratio"] = compresion_ratio
    out["donchian_upper"] = donchian_upper
    out["donchian_lower_exit"] = donchian_lower_exit
    return out


def generate_signals(df, donchian_n, atr_corto, atr_largo, ratio_compresion, salida_n):
    ind = indicators(df, donchian_n, atr_corto, atr_largo, ratio_compresion, salida_n)

    raw_entry = (df["close"] > ind["donchian_upper"]) & (
        ind["compresion_ratio"] < ratio_compresion
    )
    raw_exit = df["close"] < ind["donchian_lower_exit"]

    raw_entry = raw_entry.fillna(False)
    raw_exit = raw_exit.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_arr = raw_entry.to_numpy()
    exit_arr = raw_exit.to_numpy()
    entries_arr = entries.to_numpy().copy()
    exits_arr = exits.to_numpy().copy()

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if exit_arr[i] or bars_in_position >= HOLD_MAX:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits