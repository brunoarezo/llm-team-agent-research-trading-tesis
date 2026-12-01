import pandas as pd
import numpy as np

PARAM_SPACE = {
    "r": (10, 60, "int"),          # barras de 4h para el rango de referencia (~2-10 dias)
    "p_bajo": (0.05, 0.35, "float"),  # percentil bajo del rango para disparar entrada
    "v": (10, 60, "int"),          # ventana de la media de volumen (tics) para el agotamiento
    "p_salida": (0.4, 0.7, "float"),  # percentil de recuperacion del rango para salir
    "max_bars": (5, 40, "int"),    # maximo de barras de 4h en posicion
}


def indicators(df, r, p_bajo, v, p_salida, max_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de las ultimas r barras cerradas (incluye la barra actual, ya cerrada)
    roll_min = low.rolling(window=r, min_periods=r).min()
    roll_max = high.rolling(window=r, min_periods=r).max()
    rng = (roll_max - roll_min).replace(0, np.nan)

    # Posicion del cierre dentro del rango: 0 = extremo bajo, 1 = extremo alto
    pos = (close - roll_min) / rng

    # Media movil de volumen de tics para detectar agotamiento de actividad
    vol_ma = volume.rolling(window=v, min_periods=v).mean()

    # Fraccion de la barra recorrida desde su minimo (rebote intrabarra)
    bar_range = (high - low).replace(0, np.nan)
    rebound_frac = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["roll_min"] = roll_min
    out["roll_max"] = roll_max
    out["vol_ma"] = vol_ma
    out["volume"] = volume
    out["rebound_frac"] = rebound_frac
    return out


def generate_signals(df, r, p_bajo, v, p_salida, max_bars):
    ind = indicators(df, r, p_bajo, v, p_salida, max_bars)

    pos = ind["pos"]
    vol_ma = ind["vol_ma"]
    volume = ind["volume"]
    rebound_frac = ind["rebound_frac"]

    # Condicion de entrada: sobreextension bajista + agotamiento de actividad + rebote intrabarra
    setup = (pos < p_bajo) & (volume < vol_ma) & (rebound_frac > 0.4)
    setup = setup.fillna(False)

    # Condicion de salida por recuperacion al centro/superior del rango
    exit_level = pos > p_salida
    exit_level = exit_level.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    setup_vals = setup.to_numpy()
    exit_vals = exit_level.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(len(df.index)):
        if in_position:
            bars_held += 1
            if exit_vals[i] or bars_held >= max_bars:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if setup_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits