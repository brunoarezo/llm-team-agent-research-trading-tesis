import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapido": (5, 30, "int"),
    "n_lento": (30, 100, "int"),
    "n_pendiente": (3, 20, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_rapido, n_lento, n_pendiente, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_rapida = close.ewm(span=n_rapido, adjust=False).mean()
    ema_lenta = close.ewm(span=n_lento, adjust=False).mean()

    ema_lenta_prev = ema_lenta.shift(n_pendiente)
    pendiente_lenta = ema_lenta - ema_lenta_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["ema_rapida"] = ema_rapida
    out["ema_lenta"] = ema_lenta
    out["pendiente_lenta"] = pendiente_lenta
    out["atr14"] = atr14
    out["close_sobre_lenta"] = close - ema_lenta
    out["cruce_rapida_lenta"] = ema_rapida - ema_lenta
    return out


def generate_signals(df, n_rapido, n_lento, n_pendiente, stop_atr):
    ind = indicators(df, n_rapido, n_lento, n_pendiente, stop_atr)
    close = df["close"]

    ema_rapida = ind["ema_rapida"]
    ema_lenta = ind["ema_lenta"]
    pendiente_lenta = ind["pendiente_lenta"]
    atr14 = ind["atr14"]

    rapida_sobre_lenta = ema_rapida > ema_lenta
    cierre_sobre_lenta = close > ema_lenta
    pendiente_positiva = pendiente_lenta > 0

    condicion_entrada = rapida_sobre_lenta & cierre_sobre_lenta & pendiente_positiva

    cruce_alcista = condicion_entrada & (~condicion_entrada.shift(1).fillna(False).infer_objects(copy=False).astype(bool))

    cruce_bajista = (ema_rapida < ema_lenta) & (ema_rapida.shift(1) >= ema_lenta.shift(1))
    pendiente_negativa = pendiente_lenta < 0

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    max_precio = -np.inf

    close_vals = close.values
    high_vals = df["high"].values
    atr_vals = atr14.values
    cruce_alcista_vals = cruce_alcista.values
    cruce_bajista_vals = cruce_bajista.values
    pendiente_negativa_vals = pendiente_negativa.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if cruce_alcista_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                max_precio = high_vals[i]
        else:
            if high_vals[i] > max_precio:
                max_precio = high_vals[i]

            salida = False
            if cruce_bajista_vals[i]:
                salida = True
            elif pendiente_negativa_vals[i]:
                salida = True
            else:
                atr_actual = atr_vals[i]
                if not np.isnan(atr_actual) and stop_atr > 0:
                    if close_vals[i] <= max_precio - stop_atr * atr_actual:
                        salida = True

            if salida:
                exits_arr[i] = True
                en_posicion = False
                max_precio = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits