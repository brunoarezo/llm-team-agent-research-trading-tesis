import pandas as pd
import numpy as np

PARAM_SPACE = {
    "V": (5, 30, "int"),
    "f": (1.2, 3.0, "float"),
    "H": (3, 20, "int"),
    "umbral_tercio": (0.0, 1.0, "float"),
}


def indicators(df, V, f, H, umbral_tercio):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bajista = close < open_

    bajista_prev = bajista.shift(1)
    close_prev = close.shift(1)
    low_prev = low.shift(1)

    dos_barras_bajistas = bajista & bajista_prev
    rompe_minimo_previo = close < low_prev

    vol_medio_prev = volume.shift(1).rolling(window=V, min_periods=V).mean()
    ratio_tics = volume / vol_medio_prev
    expansion_tics = ratio_tics > f

    rango = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango
    posicion_cierre = posicion_cierre.fillna(1.0)
    en_tercio_inferior = posicion_cierre <= umbral_tercio

    out = pd.DataFrame(index=df.index)
    out["bajista"] = bajista.astype(float)
    out["dos_barras_bajistas"] = dos_barras_bajistas.astype(float)
    out["rompe_minimo_previo"] = rompe_minimo_previo.astype(float)
    out["vol_medio_prev"] = vol_medio_prev
    out["ratio_tics"] = ratio_tics
    out["expansion_tics"] = expansion_tics.astype(float)
    out["posicion_cierre"] = posicion_cierre
    out["en_tercio_inferior"] = en_tercio_inferior.astype(float)

    return out


def generate_signals(df, V, f, H, umbral_tercio):
    ind = indicators(df, V, f, H, umbral_tercio)

    close = df["close"]
    high = df["high"]

    condicion_patron = (
        (ind["dos_barras_bajistas"] > 0)
        & (ind["rompe_minimo_previo"] > 0)
        & (ind["expansion_tics"] > 0)
        & (ind["en_tercio_inferior"] > 0)
    )

    entries = condicion_patron.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = high.to_numpy()
    close_vals = close.to_numpy()

    for idx in entry_idx:
        objetivo = high_vals[idx]
        limite = min(idx + H, n - 1)
        salida_hecha = False
        for j in range(idx + 1, limite + 1):
            if close_vals[j] > objetivo:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha and limite > idx:
            exits.iloc[limite] = True

    return entries, exits