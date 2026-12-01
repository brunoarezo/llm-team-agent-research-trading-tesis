import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (40, 120, "int"),
    "n_rapido": (10, 40, "int"),
    "pendiente_n": (5, 20, "int"),
    "stop_atr": (2.0, 5.0, "float"),
}


def indicators(df, n_lento, n_rapido, pendiente_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_lenta = close.rolling(n_lento).mean()
    sma_rapida = close.rolling(n_rapido).mean()
    pendiente_lenta = sma_lenta - sma_lenta.shift(pendiente_n)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    cruce_alcista = (sma_rapida > sma_lenta) & (sma_rapida.shift(1) <= sma_lenta.shift(1))
    cruce_bajista = (sma_rapida < sma_lenta) & (sma_rapida.shift(1) >= sma_lenta.shift(1))

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["pendiente_lenta"] = pendiente_lenta
    out["atr20"] = atr20
    out["cruce_alcista"] = cruce_alcista
    out["cruce_bajista"] = cruce_bajista
    return out


def generate_signals(df, n_lento, n_rapido, pendiente_n, stop_atr):
    ind = indicators(df, n_lento, n_rapido, pendiente_n, stop_atr)
    close = df["close"]

    tendencia_alcista = close > ind["sma_lenta"]
    pendiente_positiva = ind["pendiente_lenta"] > 0

    entries_raw = tendencia_alcista & pendiente_positiva & ind["cruce_alcista"]
    entries_raw = entries_raw.fillna(False)

    salida_cruce = ind["cruce_bajista"].fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    stop_nivel = np.nan
    atr_valido = ind["atr20"].to_numpy()
    close_vals = close.to_numpy()
    entries_raw_vals = entries_raw.to_numpy()
    salida_cruce_vals = salida_cruce.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_raw_vals[i] and not np.isnan(atr_valido[i]):
                entries_arr[i] = True
                en_posicion = True
                precio_entrada = close_vals[i]
                stop_nivel = precio_entrada - stop_atr * atr_valido[i]
        else:
            salir_por_stop = close_vals[i] < stop_nivel
            salir_por_cruce = salida_cruce_vals[i]
            if salir_por_stop or salir_por_cruce:
                exits_arr[i] = True
                en_posicion = False
                precio_entrada = np.nan
                stop_nivel = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits