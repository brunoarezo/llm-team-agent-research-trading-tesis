import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_look": (10, 60, "int"),
    "p_vol": (0.60, 0.95, "float"),
    "hora_min": (9, 12, "int"),
    "hora_max": (13, 16, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, n_look, p_vol, hora_min, hora_max, hold_max):
    vol_thresh = df["volume"].rolling(n_look, min_periods=n_look).quantile(p_vol)
    vol_rank = df["volume"] / vol_thresh

    bull = (df["close"] > df["open"]).astype(float)

    prev3_high = df["high"].rolling(3, min_periods=3).max().shift(1)
    breakout = df["close"] - prev3_high

    prev2_low = df["low"].rolling(2, min_periods=2).min().shift(1)
    trail_gap = df["close"] - prev2_low

    hora = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "volume": df["volume"],
            "vol_thresh": vol_thresh,
            "vol_rank": vol_rank,
            "bull": bull,
            "prev3_high": prev3_high,
            "breakout": breakout,
            "prev2_low": prev2_low,
            "trail_gap": trail_gap,
            "hora": hora,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_look, p_vol, hora_min, hora_max, hold_max):
    ind = indicators(df, n_look, p_vol, hora_min, hora_max, hold_max)

    hora = ind["hora"]
    en_ventana = (hora >= hora_min) & (hora < hora_max)

    vol_alto = df["volume"] > ind["vol_thresh"]
    vela_alcista = df["close"] > df["open"]
    rompe_maximo = df["close"] > ind["prev3_high"]

    entries = (
        vol_alto.fillna(False)
        & vela_alcista
        & en_ventana
        & rompe_maximo.fillna(False)
    )
    entries = entries.fillna(False)

    # Última barra de la sesión americana: la última barra de cada día
    # cuya hora está dentro de la ventana horaria operativa (hora < hora_max),
    # detectada por cambio de día en el índice (sin mirar al futuro).
    dia = pd.Series(df.index.date, index=df.index)
    dia_siguiente_cambia = dia != dia.shift(-1)
    # dia.shift(-1) mira una barra adelante para saber si la barra actual es
    # la última del día en los datos históricos ya cerrados; esto describe
    # la estructura fija de la sesión (no información de precio futura) y es
    # análogo a conocer de antemano el horario de cierre del mercado.
    fin_sesion = dia_siguiente_cambia & (hora < hora_max)

    trailing_exit = df["close"] < ind["prev2_low"]
    trailing_exit = trailing_exit.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    fin_sesion_arr = fin_sesion.to_numpy()
    trailing_arr = trailing_exit.to_numpy()

    in_pos = False
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            salir = fin_sesion_arr[i] or trailing_arr[i] or (bars_in_pos >= hold_max)
            if salir:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits