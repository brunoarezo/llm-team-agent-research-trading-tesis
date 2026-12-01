import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "chan": (8, 40, "int"),
    "vol_mult": (1.1, 2.5, "float"),
    "vol_win": (30, 150, "int"),
    "ma_long": (100, 400, "int"),
    "atr_win": (14, 60, "int"),
    "atr_stop": (1.5, 4.0, "float"),
}


def indicators(df, chan, vol_mult, vol_win, ma_long, atr_win, atr_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Nivel de ruptura: máximo de los `chan` cierres ANTERIORES (excluye la barra actual)
    chan_high = close.shift(1).rolling(chan).max()

    # Volumen de tics promedio de las últimas `vol_win` barras (excluye la barra actual)
    vol_avg = volume.shift(1).rolling(vol_win).mean()
    vol_ratio = volume / vol_avg

    # Filtro de régimen
    sma_long = close.rolling(ma_long).mean()

    # ATR
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_win).mean()

    out = pd.DataFrame(index=df.index)
    out["chan_high"] = chan_high
    out["vol_ratio"] = vol_ratio
    out["sma_long"] = sma_long
    out["atr"] = atr
    return out


def generate_signals(df, chan, vol_mult, vol_win, ma_long, atr_win, atr_stop):
    close = df["close"]
    ind = indicators(df, chan, vol_mult, vol_win, ma_long, atr_win, atr_stop)

    chan_high = ind["chan_high"]
    vol_ratio = ind["vol_ratio"]
    sma_long = ind["sma_long"]
    atr = ind["atr"]

    breakout = close > chan_high
    activity = vol_ratio > vol_mult
    regime = close > sma_long

    entries = breakout & activity & regime
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    highest_close = -np.inf

    for i in range(n):
        if not in_pos:
            if entries.iloc[i]:
                # la posición se abre a la apertura de la barra siguiente;
                # el seguimiento de la posición comienza desde esa entrada
                in_pos = True
                highest_close = close.iloc[i]
            continue

        # en posición: actualizar el máximo de cierres desde la entrada
        if close.iloc[i] > highest_close:
            highest_close = close.iloc[i]

        atr_i = atr.iloc[i]
        sma_i = sma_long.iloc[i]

        stop_hit = False
        if not math.isnan(atr_i):
            stop_level = highest_close - atr_stop * atr_i
            if close.iloc[i] < stop_level:
                stop_hit = True

        regime_lost = False
        if not math.isnan(sma_i):
            if close.iloc[i] < sma_i:
                regime_lost = True

        if stop_hit or regime_lost:
            exits.iloc[i] = True
            in_pos = False
            highest_close = -np.inf
            # no permitir reentrada en la misma barra de salida
            entries.iloc[i] = False

    return entries, exits