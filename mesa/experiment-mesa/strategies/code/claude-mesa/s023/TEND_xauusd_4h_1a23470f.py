import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (5, 30, "int"),
    "p": (1, 6, "int"),
    "hold": (3, 13, "int"),
}


def indicators(df, m, p, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Techo H: maximo de los high de las m barras que terminan p barras antes de t
    # (desde t-m-p hasta t-p-1). shift(p+1) coloca el valor de t-p-1 en t;
    # rolling(m).max() sobre esa serie desplazada toma el maximo de las m barras
    # que terminan en t-p-1.
    H = high.shift(p + 1).rolling(window=m, min_periods=m).max()

    # Repisa: barras t-p hasta t-1 -> shift(1) coloca el valor de t-1 en t;
    # rolling(p) sobre esa serie desplazada toma las p barras t-p .. t-1.
    repisa_high_max = high.shift(1).rolling(window=p, min_periods=p).max()
    repisa_low_min = low.shift(1).rolling(window=p, min_periods=p).min()

    threshold = H * 0.995

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "H": H,
            "threshold": threshold,
            "repisa_high_max": repisa_high_max,
            "repisa_low_min": repisa_low_min,
            "close": close,
            "open": open_,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, p, hold):
    ind = indicators(df, m, p, hold)

    H = ind["H"]
    threshold = ind["threshold"]
    repisa_high_max = ind["repisa_high_max"]
    repisa_low_min = ind["repisa_low_min"]
    close = ind["close"]
    open_ = ind["open"]
    hour = ind["hour"]

    cond1 = repisa_high_max < H
    cond2 = repisa_low_min > threshold
    cond3 = (close > H) & (close > open_)
    cond4 = hour != 0

    valid = H.notna() & threshold.notna() & repisa_high_max.notna() & repisa_low_min.notna()

    entries = cond1 & cond2 & cond3 & cond4 & valid
    entries = entries.fillna(False)

    # Salidas:
    # (b) invalidacion: close cae por debajo de H*0.995 (umbral fijo al momento
    #     de la entrada que corresponde a esa barra de entrada concreta,
    #     aproximado aqui bar a bar con el umbral vigente en cada barra, ya que
    #     solo hay una posicion abierta a la vez por construccion de la idea).
    invalidation_raw = (close < threshold) & threshold.notna()

    # (a) por tiempo: hold barras despues de la entrada.
    time_exit_raw = entries.shift(hold, fill_value=False)

    # (c) tope duro: 14 barras despues de la entrada, por encima del maximo
    #     de la rejilla declarada.
    hardstop_exit_raw = entries.shift(14, fill_value=False)

    exit_raw = (invalidation_raw | time_exit_raw | hardstop_exit_raw).fillna(False)

    # En las tres ramas: si la barra de salida cae en hora 00:00 (no operable),
    # la salida se posterga al cierre de la barra siguiente (04:00). Esto usa
    # solo informacion de la barra actual para afectar la siguiente, nunca al
    # reves.
    is_midnight = hour == 0
    masked_at_midnight = exit_raw & is_midnight
    exit_signal = exit_raw & (~is_midnight)
    postponed = masked_at_midnight.shift(1, fill_value=False)
    exit_signal = (exit_signal | postponed).fillna(False)

    exits = exit_signal

    return entries.astype(bool), exits.astype(bool)