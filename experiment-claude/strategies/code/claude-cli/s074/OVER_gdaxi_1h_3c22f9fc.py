import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 20, "int"),
    "hora_apertura": (6, 11, "int"),
    "umbral_rango": (1.0, 3.0, "float"),
    "ventana_n": (5, 30, "int"),
    "hold_max": (10, 40, "int"),
}


def indicators(df, hora_cierre, hora_apertura, umbral_rango, ventana_n, hold_max):
    idx = df.index
    hours = pd.Series(idx.hour, index=idx)
    dates = pd.Series(idx.normalize(), index=idx)

    session_mask = (hours >= hora_apertura) & (hours <= hora_cierre)

    # Máximo/mínimo acumulados dentro de cada día, solo con barras de sesión.
    # cummax/cummin con skipna propaga el último valor conocido en las barras
    # fuera de sesión, sin usar información futura.
    high_sesion = df["high"].where(session_mask)
    low_sesion = df["low"].where(session_mask)

    high_acum = high_sesion.groupby(dates).cummax()
    low_acum = low_sesion.groupby(dates).cummin()

    rango_acum = high_acum - low_acum  # en la barra de hora_cierre = rango completo del día

    close_bar = hours == hora_cierre

    # Serie con un valor por día (el rango final de la sesión), muestreada
    # únicamente en las barras de cierre.
    rango_en_cierre = rango_acum.where(close_bar)
    rango_diario = rango_en_cierre.dropna()

    # Media de los N días previos, excluyendo el día en curso (shift(1)).
    media_prev = rango_diario.rolling(ventana_n).mean().shift(1)

    # Se propaga hacia adelante para tener un valor continuo alineado con df.
    media_prev_full = media_prev.reindex(df.index).ffill()

    ratio_rango = rango_acum / media_prev_full

    out = pd.DataFrame(index=df.index)
    out["rango_sesion_acum"] = rango_acum
    out["media_rango_prev"] = media_prev_full
    out["ratio_rango"] = ratio_rango
    return out


def generate_signals(df, hora_cierre, hora_apertura, umbral_rango, ventana_n, hold_max):
    ind = indicators(df, hora_cierre, hora_apertura, umbral_rango, ventana_n, hold_max)
    ratio = ind["ratio_rango"]

    idx = df.index
    n = len(idx)
    hours = idx.hour

    close_bar = pd.Series(hours == hora_cierre, index=idx)
    open_bar_arr = (hours == hora_apertura)

    entries = close_bar & (ratio < umbral_rango) & ratio.notna()
    entries = entries.fillna(False)

    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        limit = min(pos + hold_max, n - 1)
        exit_pos = None
        for j in range(pos + 1, limit + 1):
            if open_bar_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits