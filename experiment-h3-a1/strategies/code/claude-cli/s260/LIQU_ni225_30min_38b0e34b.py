import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (0, 22, "int"),
    "ancho_horas": (2, 8, "int"),
    "n_lookback": (3, 20, "int"),
    "k_mecha": (1.0, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def _in_window(hours, h_ini, ancho_horas):
    fin = (h_ini + ancho_horas) % 24
    if h_ini < fin:
        return (hours >= h_ini) & (hours < fin)
    else:
        return (hours >= h_ini) | (hours < fin)


def indicators(df, h_ini, ancho_horas, n_lookback, k_mecha, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    hours = df.index.hour
    en_ventana = pd.Series(_in_window(hours, h_ini, ancho_horas), index=df.index)

    min_previo = low.shift(1).rolling(window=n_lookback, min_periods=n_lookback).min()

    cuerpo = (close - open_).abs()
    rango_bajo = open_.where(open_ < close, close) - low
    mecha_inferior = np.where((open_ < close), open_ - low, close - low)
    mecha_inferior = pd.Series(mecha_inferior, index=df.index).clip(lower=0)

    perfora_minimo = low < min_previo
    cierre_recupera = close > min_previo
    mecha_ratio = mecha_inferior / cuerpo.replace(0, np.nan)
    mecha_suficiente = mecha_inferior > (k_mecha * cuerpo)

    out = pd.DataFrame(index=df.index)
    out["en_ventana"] = en_ventana.astype(float)
    out["min_previo"] = min_previo
    out["mecha_inferior"] = mecha_inferior
    out["cuerpo"] = cuerpo
    out["mecha_ratio"] = mecha_ratio
    out["perfora_minimo"] = perfora_minimo.astype(float)
    out["cierre_recupera"] = cierre_recupera.astype(float)
    out["mecha_suficiente"] = mecha_suficiente.astype(float)
    out["max_barra_entrada"] = high

    return out


def generate_signals(df, h_ini, ancho_horas, n_lookback, k_mecha, hold_bars):
    ind = indicators(df, h_ini, ancho_horas, n_lookback, k_mecha, hold_bars)

    setup = (
        (ind["en_ventana"] > 0)
        & (ind["perfora_minimo"] > 0)
        & (ind["cierre_recupera"] > 0)
        & (ind["mecha_suficiente"] > 0)
    )

    entries = setup.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"]
    close = df["close"]

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        high_entrada = high.iloc[pos]
        limite = min(pos + hold_bars, n - 1)
        salida_pos = limite
        for j in range(pos + 1, limite + 1):
            if close.iloc[j] > high_entrada:
                salida_pos = j
                break
        exits.iloc[salida_pos] = True

    return entries, exits