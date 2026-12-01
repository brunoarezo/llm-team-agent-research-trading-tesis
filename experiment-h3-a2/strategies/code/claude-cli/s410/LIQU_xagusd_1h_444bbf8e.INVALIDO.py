import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_act": (10, 100, "int"),
    "umbral_caida": (0.002, 0.02, "float"),
    "umbral_tics": (0.3, 0.95, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, vent_act, umbral_caida, umbral_tics, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Serie de la "barra anterior" respecto a cada fila (shift(1)).
    open_prev = open_.shift(1)
    close_prev = close.shift(1)
    high_prev = high.shift(1)
    low_prev = low.shift(1)
    volume_prev = volume.shift(1)

    # Desplazamiento de la barra anterior.
    desplazamiento = (close_prev - open_prev) / open_prev

    # Media de volumen calculada hasta DOS barras atrás (excluye la barra
    # anterior de su propia media, para no autocorrelacionar el filtro).
    vol_media_hist = volume.shift(2).rolling(vent_act, min_periods=vent_act).mean()
    ratio_actividad = volume_prev / vol_media_hist

    # Rango normalizado de la barra anterior, comparado contra su propia
    # media histórica (también hasta dos barras atrás).
    rango_serie = (high - low) / close
    rango_prev = rango_serie.shift(1)
    rango_media_hist = rango_serie.shift(2).rolling(vent_act, min_periods=vent_act).mean()
    rango_norm = rango_prev / rango_media_hist

    out = pd.DataFrame(
        {
            "desplazamiento": desplazamiento,
            "ratio_actividad": ratio_actividad,
            "rango_norm": rango_norm,
            "open_prev": open_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vent_act, umbral_caida, umbral_tics, hold_max):
    ind = indicators(df, vent_act, umbral_caida, umbral_tics, hold_max)

    desplazamiento = ind["desplazamiento"]
    ratio_actividad = ind["ratio_actividad"]
    rango_norm = ind["rango_norm"]

    señal_cruda = (
        (desplazamiento < -umbral_caida)
        & (ratio_actividad < umbral_tics)
        & (rango_norm > 1.0)
    ).fillna(False)

    n = len(df)
    open_arr = df["open"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)
    señal_arr = señal_cruda.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_open = np.nan
    entry_desp = np.nan
    barras_en_pos = 0

    for i in range(n):
        if in_position:
            barras_en_pos += 1
            umbral_recuperacion = entry_open * (1 - 0.5 * entry_desp)
            recupero = close_arr[i] > umbral_recuperacion
            vencio_tiempo = barras_en_pos >= hold_max
            if recupero or vencio_tiempo:
                exits[i] = True
                in_position = False
                entry_open = np.nan
                entry_desp = np.nan
                barras_en_pos = 0
        else:
            if señal_arr[i]:
                entries[i] = True
                in_position = True
                entry_open = open_arr[i]
                entry_desp = desplazamiento.iloc[i]
                barras_en_pos = 0

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas