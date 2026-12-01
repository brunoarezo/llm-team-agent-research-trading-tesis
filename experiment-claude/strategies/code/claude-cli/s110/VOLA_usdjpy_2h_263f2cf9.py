import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 40, "int"),
    "rango_mult": (1.3, 3.0, "float"),
    "impulso_n": (3, 15, "int"),
    "impulso_max": (0.005, 0.03, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, rango_n, rango_mult, impulso_n, impulso_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_barra = high - low
    rango_medio_prev = rango_barra.shift(1).rolling(rango_n).mean()

    posicion_en_rango = (close - low) / rango_barra.replace(0, np.nan)

    impulso = close.pct_change(impulso_n)

    ma_rango_n = close.rolling(rango_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_barra"] = rango_barra
    out["rango_medio_prev"] = rango_medio_prev
    out["posicion_en_rango"] = posicion_en_rango
    out["impulso"] = impulso
    out["ma_rango_n"] = ma_rango_n
    return out


def generate_signals(df, rango_n, rango_mult, impulso_n, impulso_max, hold_max):
    ind = indicators(df, rango_n, rango_mult, impulso_n, impulso_max, hold_max)
    close = df["close"]

    expansion = ind["rango_barra"] > (rango_mult * ind["rango_medio_prev"])
    cierre_tercio_inferior = ind["posicion_en_rango"] < 0.33
    impulso_negativo_moderado = (ind["impulso"] < 0) & (ind["impulso"] > -impulso_max)

    entries_raw = expansion & cierre_tercio_inferior & impulso_negativo_moderado
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    ma_vals = ind["ma_rango_n"].values
    entry_vals = entries_raw.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            supera_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            if supera_ma or barras_en_posicion >= hold_max:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits