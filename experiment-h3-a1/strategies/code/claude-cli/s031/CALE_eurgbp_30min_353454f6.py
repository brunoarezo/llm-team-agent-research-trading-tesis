import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Reversion al cierre del efecto de fijacion del fixing europeo en EURGBP
#
# Mecanica (barras de 30 min, indexadas por el INICIO de cada barra):
#   - La barra que ARRANCA a las `entry_hour`:00 es la barra de entrada
#     (abarca entry_hour:00 - entry_hour:30). Su precio de apertura coincide
#     con el cierre de la barra anterior (entry_hour-1:30 - entry_hour:00).
#   - d = close(barra entry_hour-1:30..entry_hour:00) - close(barra
#         entry_hour-1:00..entry_hour-1:30)
#     Es decir, el movimiento del ultimo tramo de 30 min antes del fixing.
#     En terminos de shift respecto a la barra de entrada: d = close.shift(1)
#     - close.shift(2). Ambos valores ya son conocidos en el instante en que
#     arranca la barra de entrada -> no hay dato futuro.
#   - close_ref = close.shift(2) = cierre de la barra "entry_hour-1:00", la
#     referencia contra la que se mide la "recuperacion" del precio.
#   - umbral = k * desviacion tipica de d de los `vol_window` dias habiles
#     ANTERIORES (se calcula sobre una serie de un valor por dia -solo en las
#     barras de entrada- y se aplica shift(1) en unidades de dia para excluir
#     el propio dia). El resultado se reindexa a las barras de 30 min sin
#     ffill/bfill: queda NaN fuera de las barras de entrada, por lo que nunca
#     se "filtra" hacia atras dentro del mismo dia.
#   - Entrada larga en la barra de entrada si d < 0 y |d| > umbral.
#   - Salida programada `hold_bars` barras despues (incluyendo la de
#     entrada), o antes si en alguna barra intermedia el cierre recupera
#     close_ref. Ambas condiciones se construyen desplazando (shift positivo,
#     es decir hacia adelante en el tiempo, usando solo informacion pasada)
#     el propio flag de entrada y el valor de close_ref fijado en la entrada.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "entry_hour": (13, 19, "int"),     # hora local de la barra de entrada (centro: 16)
    "k": (0.15, 1.05, "float"),        # multiplicador de la desv. tipica (centro: ~0.6)
    "vol_window": (15, 65, "int"),     # dias habiles para la desv. tipica de d (centro: 40)
    "hold_bars": (2, 6, "int"),        # barras de 30min mantenidas, incl. la de entrada (centro: ~4, spec: 3)
}


def _entry_mask(df, entry_hour):
    idx = df.index
    return pd.Series((idx.hour == entry_hour) & (idx.minute == 0), index=idx)


def _fixing_stats(df, entry_hour, k, vol_window):
    close = df["close"]
    idx = df.index

    is_entry_bar = _entry_mask(df, entry_hour)

    # Desplazamiento del tramo de fixing y referencia previa: solo usan
    # informacion de barras anteriores (shift positivo = pasado).
    d = close.shift(1) - close.shift(2)
    close_ref = close.shift(2)

    # Serie "rala": un valor por dia, solo en la barra de entrada.
    d_entry_sparse = d.where(is_entry_bar).dropna()

    # Desv. tipica sobre los `vol_window` dias habiles ANTERIORES (shift(1)
    # en unidades de dia excluye el propio dia). Se reindexa sin relleno
    # alguno: fuera de las barras de entrada queda NaN, nunca se propaga
    # hacia horas anteriores del mismo dia.
    vol_sparse = d_entry_sparse.rolling(window=vol_window, min_periods=vol_window).std().shift(1)
    vol = vol_sparse.reindex(idx)
    threshold = k * vol

    return is_entry_bar, d, close_ref, vol, threshold


def indicators(df, entry_hour, k, vol_window, hold_bars):
    is_entry_bar, d, close_ref, vol, threshold = _fixing_stats(df, entry_hour, k, vol_window)

    out = pd.DataFrame(index=df.index)
    out["d"] = d
    out["close_ref"] = close_ref.where(is_entry_bar)
    out["vol"] = vol
    out["threshold"] = threshold
    out["is_entry_bar"] = is_entry_bar.astype(float)
    return out


def generate_signals(df, entry_hour, k, vol_window, hold_bars):
    close = df["close"]
    idx = df.index

    is_entry_bar, d, close_ref, vol, threshold = _fixing_stats(df, entry_hour, k, vol_window)

    entries = is_entry_bar & (d < 0) & (d.abs() > threshold)
    entries = entries.fillna(False).astype(bool)

    # Salida programada: hold_bars barras despues de la entrada (incluyendo
    # la propia barra de entrada como barra 1). shift positivo = solo usa
    # el pasado (el flag de entrada de "hold_bars-1" barras atras).
    scheduled_exit = entries.shift(hold_bars - 1, fill_value=False)

    # Salida anticipada por recuperacion del precio: en cada barra
    # intermedia se comprueba si el cierre actual iguala o supera el
    # close_ref FIJADO en la barra de entrada correspondiente. Se obtiene
    # desplazando tanto el flag de entrada como close_ref (ambos hacia
    # adelante, usando solo el pasado) el mismo numero de barras.
    close_ref_at_entry = close_ref.where(is_entry_bar)
    early_exit = pd.Series(False, index=idx)
    for i in range(1, hold_bars - 1):
        entry_i_bars_ago = entries.shift(i, fill_value=False)
        ref_i_bars_ago = close_ref_at_entry.shift(i)
        early_exit = early_exit | (entry_i_bars_ago & (close >= ref_i_bars_ago))

    exits = (scheduled_exit | early_exit).fillna(False).astype(bool)

    return entries, exits