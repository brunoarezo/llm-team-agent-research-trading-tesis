import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult": (1.2, 3.0, "float"),
    "pos_umbral": (0.2, 0.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, atr_n, mult, pos_umbral, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    atr = rango.rolling(atr_n, min_periods=atr_n).mean()

    close_pos = (close - low) / (high - low).replace(0, np.nan)

    expansion = rango > (mult * atr)
    bajista = close < close.shift(1)
    parte_baja = close_pos < pos_umbral

    punto_medio = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["close_pos"] = close_pos
    out["expansion"] = expansion
    out["bajista"] = bajista
    out["parte_baja"] = parte_baja
    out["punto_medio"] = punto_medio
    return out


def generate_signals(df, atr_n, mult, pos_umbral, hold_max):
    ind = indicators(df, atr_n, mult, pos_umbral, hold_max)

    entries = (
        ind["expansion"].fillna(False)
        & ind["parte_baja"].fillna(False)
        & ind["bajista"].fillna(False)
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    punto_medio = ind["punto_medio"]

    in_pos = False
    entry_idx = -1
    entry_mid = np.nan

    for i in range(n):
        if in_pos:
            barras_transcurridas = i - entry_idx
            salida_por_objetivo = close.iloc[i] > entry_mid
            salida_por_tiempo = barras_transcurridas >= hold_max
            if salida_por_objetivo or salida_por_tiempo:
                exits.iloc[i] = True
                in_pos = False

        if (not in_pos) and bool(entries.iloc[i]):
            in_pos = True
            entry_idx = i
            entry_mid = punto_medio.iloc[i]

    entries = entries & ~entries.shift(1).fillna(False).astype(bool) | entries
    return entries, exits