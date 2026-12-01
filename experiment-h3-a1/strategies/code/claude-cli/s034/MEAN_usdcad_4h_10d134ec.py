import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_racha": (2, 7, "int"),
    "sma_periodo": (10, 50, "int"),
    "max_barras": (2, 15, "int"),
}


def indicators(df, n_racha, sma_periodo, max_barras):
    close = df["close"]

    # Media móvil de contexto (sobreextensión bajista)
    sma = close.rolling(window=sma_periodo, min_periods=sma_periodo).mean()

    # Racha de cierres consecutivos a la baja, usando solo información pasada
    down = (close < close.shift(1)).astype(int)
    grupo = (down != down.shift(1)).cumsum()
    racha_bruta = down.groupby(grupo).cumcount() + 1
    racha_bajista = racha_bruta.where(down == 1, 0).astype(float)

    # Cierre por encima del cierre previo (usado en la lógica de salida)
    cierre_al_alza = (close > close.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "racha_bajista": racha_bajista,
            "cierre_al_alza": cierre_al_alza,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_racha, sma_periodo, max_barras):
    ind = indicators(df, n_racha, sma_periodo, max_barras)
    close = df["close"]

    condicion_entrada = (ind["racha_bajista"] >= n_racha) & (close < ind["sma"])

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    entrada_vals = condicion_entrada.values
    n = len(df)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            subio = close_vals[i] > close_vals[i - 1] if i > 0 else False
            if subio or barras_en_posicion >= max_barras:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entrada_vals[i]:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_posicion = 0

    return entries, exits