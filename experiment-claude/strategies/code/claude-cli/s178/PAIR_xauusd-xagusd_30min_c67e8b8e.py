import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hora_inicio": (6, 18, "int"),
    "hold_max": (10, 120, "int"),
}

_VENTANA_HORAS = 4  # ancho fijo de la franja de solape Londres-Nueva York


def indicators(df_a, df_b, lookback, entry_z, exit_z, hora_inicio, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    sigma = spread.rolling(window=lookback, min_periods=lookback).std()
    z = (spread - media) / sigma

    hora = spread.index.hour
    fin_ventana = (hora_inicio + _VENTANA_HORAS) % 24
    if hora_inicio < fin_ventana:
        en_ventana_arr = (hora >= hora_inicio) & (hora < fin_ventana)
    else:
        en_ventana_arr = (hora >= hora_inicio) | (hora < fin_ventana)
    en_ventana = pd.Series(en_ventana_arr, index=spread.index).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "en_ventana": en_ventana,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hora_inicio, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hora_inicio, hold_max)
    z = ind["z"]
    en_ventana = ind["en_ventana"].astype(bool)
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    ventana_vals = en_ventana.values

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        vi = ventana_vals[i]

        if posicion == 0:
            if vi and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = (abs(zi) < exit_z) or (barras_en_posicion >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto