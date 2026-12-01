import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_umbral": (0.15, 0.45, "float"),
    "rango_mult": (1.05, 2.0, "float"),
    "rango_n": (10, 40, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, pos_umbral, rango_mult, rango_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_medio = rango.rolling(rango_n, min_periods=rango_n).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        posicion = (close - low) / rango
    posicion = posicion.replace([np.inf, -np.inf], np.nan)

    expansion = rango / rango_medio
    volumen_prev = volume.shift(1)
    agotamiento = volume < volumen_prev

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["posicion"] = posicion
    out["expansion"] = expansion
    out["volumen_actual"] = volume
    out["volumen_prev"] = volumen_prev
    out["agotamiento"] = agotamiento.astype(float)
    return out


def generate_signals(df, pos_umbral, rango_mult, rango_n, hold_max):
    ind = indicators(df, pos_umbral, rango_mult, rango_n, hold_max)

    posicion = ind["posicion"]
    expansion = ind["expansion"]
    agotamiento = ind["agotamiento"] > 0.5

    setup_valido = posicion.notna() & expansion.notna()

    entries = (
        setup_valido
        & (posicion < pos_umbral)
        & (expansion > rango_mult)
        & agotamiento
    )
    entries = entries.fillna(False)

    high = df["high"]
    close = df["close"]
    n = len(df)

    exits = pd.Series(False, index=df.index)

    en_posicion = False
    high_entrada = np.nan
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_por_descompresion = close_arr[i] > high_entrada
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_descompresion or salida_por_tiempo:
                exits_arr[i] = True
                en_posicion = False
                high_entrada = np.nan
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            high_entrada = high_arr[i]
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits