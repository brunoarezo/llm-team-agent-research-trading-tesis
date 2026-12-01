import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (60, 300, "int"),   # ventana de la media que define el régimen estructural (tendencia de fondo)
    "n_corto": (10, 60, "int"),    # ventana de la media de referencia de corto plazo (nivel de "régimen")
    "k": (0.5, 3.0, "float"),      # multiplicador de ATR para fijar la banda de retroceso
    "atr_n": (5, 30, "int"),       # periodo del ATR
    "hold_max": (5, 40, "int"),    # barras máximas en posición antes de salir por tiempo
}


def indicators(df, n_largo, n_corto, k, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    banda_inferior = sma_corto - k * atr
    regimen_alcista = (close > sma_largo).astype(float)

    out = pd.DataFrame(
        {
            "sma_largo": sma_largo,
            "sma_corto": sma_corto,
            "atr": atr,
            "banda_inferior": banda_inferior,
            "regimen_alcista": regimen_alcista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_largo, n_corto, k, atr_n, hold_max):
    ind = indicators(df, n_largo, n_corto, k, atr_n, hold_max)
    close = df["close"]
    low = df["low"]

    regimen_alcista = close > ind["sma_largo"]
    banda_inferior = ind["banda_inferior"]

    debajo_banda = close < banda_inferior

    # "habiendo estado por encima de esa media en las últimas barras": exige que en
    # alguna de las 3 barras cerradas previas el precio estuviera por encima de la
    # banda, para captar el primer cruce hacia abajo y no un precio ya persistentemente
    # deprimido (barras siempre cerradas, sin usar la barra actual).
    estuvo_encima = pd.Series(False, index=df.index)
    for i in range(1, 4):
        estuvo_encima = estuvo_encima | (close.shift(i) >= banda_inferior.shift(i))

    estabilizacion = close > low.shift(1)

    entries_raw = (
        regimen_alcista & debajo_banda & estuvo_encima & estabilizacion
    ).fillna(False)

    exit_price_signal = (close > ind["sma_corto"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_arr = entries_raw.to_numpy()
    exit_arr = exit_price_signal.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_arr[i] or bars_in_position >= hold_max:
                exits.iat[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits