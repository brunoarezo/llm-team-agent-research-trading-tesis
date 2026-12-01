import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 16, "int"),
    "sma_regimen": (100, 300, "int"),
    "hora_salida": (10, 12, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_n": (7, 28, "int"),
}


def indicators(df, hora_entrada, sma_regimen, hora_salida, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_regimen, min_periods=sma_regimen).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = df.index.hour
    es_hora_entrada = pd.Series(hour == hora_entrada, index=df.index)
    es_hora_salida = pd.Series(hour == hora_salida, index=df.index)
    regimen_alcista = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma_regimen"] = sma
    out["atr"] = atr
    out["es_hora_entrada"] = es_hora_entrada
    out["es_hora_salida"] = es_hora_salida
    out["regimen_alcista"] = regimen_alcista
    return out


def generate_signals(df, hora_entrada, sma_regimen, hora_salida, stop_atr, atr_n):
    ind = indicators(df, hora_entrada, sma_regimen, hora_salida, stop_atr, atr_n)

    entries = (ind["es_hora_entrada"] & ind["regimen_alcista"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    es_hora_salida = ind["es_hora_salida"].to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_price = np.nan
    stop_price = np.nan

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            # Comprueba stop y salida por hora sobre la barra actual (ya cerrada)
            if close[i] < stop_price:
                exits_arr[i] = True
                in_position = False
            elif es_hora_salida[i]:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            # La entrada real ocurre en la apertura de la barra siguiente;
            # para el seguimiento de estado usamos el cierre de la barra de señal
            # como referencia de precio de entrada (aprox. a la apertura siguiente).
            in_position = True
            entry_price = close[i]
            atr_ref = atr_vals[i]
            if np.isnan(atr_ref):
                atr_ref = 0.0
            stop_price = entry_price - stop_atr * atr_ref

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits