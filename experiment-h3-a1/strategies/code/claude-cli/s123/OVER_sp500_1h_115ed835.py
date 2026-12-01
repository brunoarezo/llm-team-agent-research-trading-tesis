import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_apertura": (6, 12, "int"),
    "hora_cierre": (13, 20, "int"),
    "umbral_cierre_debil": (0.05, 0.45, "float"),
    "hold_max_barras": (10, 40, "int"),
}


def indicators(df, hora_apertura, hora_cierre, umbral_cierre_debil, hold_max_barras):
    idx = df.index
    hours = idx.hour

    # Barras que pertenecen a la sesion de contado (apertura..cierre, inclusive)
    in_session = (hours >= hora_apertura) & (hours <= hora_cierre)

    # Clave de dia para resetear el rango de sesion cada jornada
    session_date = idx.normalize()

    high_masked = df["high"].where(in_session)
    low_masked = df["low"].where(in_session)

    # Maximo/minimo acumulado DENTRO del dia y solo con barras ya cerradas
    # (cummax/cummin son causales: en la barra i solo usan datos <= i)
    session_high = high_masked.groupby(session_date).cummax()
    session_low = low_masked.groupby(session_date).cummin()

    rango_sesion = session_high - session_low
    rango_seguro = rango_sesion.replace(0, np.nan)
    ratio_cierre = (df["close"] - session_low) / rango_seguro

    out = pd.DataFrame(
        {
            "in_session": in_session.astype(int),
            "session_high": session_high,
            "session_low": session_low,
            "rango_sesion": rango_sesion,
            "ratio_cierre": ratio_cierre,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_apertura, hora_cierre, umbral_cierre_debil, hold_max_barras):
    ind = indicators(df, hora_apertura, hora_cierre, umbral_cierre_debil, hold_max_barras)

    hours = df.index.hour
    is_close_bar = hours == hora_cierre

    weak_close = ind["ratio_cierre"] < umbral_cierre_debil
    raw_entry = (is_close_bar & weak_close.fillna(False)).to_numpy()

    hours_arr = hours.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_trade = False
    bars_held = 0

    for i in range(n):
        if in_trade:
            bars_held += 1
            if hours_arr[i] == hora_apertura or bars_held >= hold_max_barras:
                exits[i] = True
                in_trade = False
                bars_held = 0

        if (not in_trade) and raw_entry[i]:
            entries[i] = True
            in_trade = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits