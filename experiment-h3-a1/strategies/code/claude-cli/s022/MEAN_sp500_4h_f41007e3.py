import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_racha": (3, 5, "int"),
    "n_lookback": (30, 60, "int"),
    "umbral_caida": (0.8, 2.5, "float"),
    "hold_bars": (6, 18, "int"),
}


def indicators(df, n_racha, n_lookback, umbral_caida, hold_bars):
    close = df["close"]

    down = (close < close.shift(1)).astype(int)

    def _racha_actual(vals):
        racha = 0
        for v in vals:
            if v == 1:
                racha += 1
            else:
                racha = 0
        return racha

    racha_bajista = down.rolling(window=n_racha, min_periods=n_racha).apply(
        _racha_actual, raw=True
    )

    max_lookback = close.rolling(window=n_lookback, min_periods=n_lookback).max()
    retorno_desde_max = (close - max_lookback) / max_lookback * 100.0

    out = pd.DataFrame(index=df.index)
    out["racha_bajista"] = racha_bajista
    out["max_lookback"] = max_lookback
    out["retorno_desde_max"] = retorno_desde_max

    return out


def generate_signals(df, n_racha, n_lookback, umbral_caida, hold_bars):
    ind = indicators(df, n_racha, n_lookback, umbral_caida, hold_bars)
    close = df["close"]

    racha_ok = ind["racha_bajista"] >= n_racha
    caida_ok = ind["retorno_desde_max"] <= -umbral_caida

    entries_raw = (racha_ok & caida_ok).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1
    close_prev_entrada = np.nan

    idx = df.index
    n = len(idx)

    for i in range(n):
        if not en_posicion:
            if entries_raw.iloc[i] and i >= 1:
                en_posicion = True
                barra_entrada = i
                close_prev_entrada = close.iloc[i - 1]
                entries.iloc[i] = True
        else:
            barras_transcurridas = i - barra_entrada
            recuperado = close.iloc[i] > close_prev_entrada
            tiempo_agotado = barras_transcurridas >= hold_bars

            if recuperado or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                close_prev_entrada = np.nan

    return entries, exits