import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (15, 23, "int"),   # hora GMT (0-23) del viernes en la que se busca entrar
    "hora_salida": (0, 11, "int"),     # hora GMT (0-23) del lunes a partir de la cual se busca salir
    "atr_n": (5, 30, "int"),           # nº de barras para el rango verdadero medio (ATR simple)
    "mult_vol": (1.0, 3.0, "float"),   # múltiplo máximo del ATR respecto a su mediana móvil de 500 barras
    "hold_max": (24, 120, "int"),      # nº máximo de barras en cartera antes de forzar la salida (festivos)
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hpc = (df["high"] - prev_close).abs()
    lpc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
    return tr


def indicators(df, hora_entrada, hora_salida, atr_n, mult_vol, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(window=500, min_periods=min(100, 500)).median()
    vol_ratio = atr / atr_median

    hour = pd.Series(df.index.hour, index=df.index)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... viernes=4, domingo=6

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_median_500": atr_median,
            "vol_ratio": vol_ratio,
            "hour": hour,
            "dayofweek": dayofweek,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, atr_n, mult_vol, hold_max):
    ind = indicators(df, hora_entrada, hora_salida, atr_n, mult_vol, hold_max)

    hour = ind["hour"]
    dow = ind["dayofweek"]
    vol_ratio = ind["vol_ratio"]

    # Filtro de régimen: solo entrar si el mercado no está en liquidación violenta.
    vol_ok = vol_ratio <= mult_vol
    vol_ok = vol_ok.fillna(False)

    # Entrada: cierre de la barra del viernes cuya hora sea hora_entrada, con filtro de vol.
    friday_entry = (dow == 4) & (hour == hora_entrada)
    entries = (friday_entry & vol_ok).fillna(False).astype(bool)

    # Salida natural: primera barra del lunes con hora >= hora_salida.
    monday_exit = ((dow == 0) & (hour >= hora_salida)).fillna(False).astype(bool)

    exits_arr = monday_exit.to_numpy(copy=True)
    entries_arr = entries.to_numpy()
    n = len(df)

    # Salida forzada por tiempo: si tras hold_max barras desde la entrada no se ha
    # cerrado (festivos, datos faltantes), se fuerza el cierre en esa barra.
    entry_positions = np.flatnonzero(entries_arr)
    for pos in entry_positions:
        forced_idx = pos + hold_max
        if forced_idx < n:
            exits_arr[forced_idx] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits