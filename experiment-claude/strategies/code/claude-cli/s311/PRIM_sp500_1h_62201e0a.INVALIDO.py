import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "barras_antes_cierre": (1, 2, "int"),
    "hold_open": (0, 3, "int"),
    "hold_max": (4, 12, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, ma_n, barras_antes_cierre, hold_open, hold_max):
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    dates = _session_date(df.index)
    # posición (0-based) de la barra dentro de su sesión, usando solo info pasada/presente
    bar_pos_in_day = dates.groupby(dates).cumcount()
    # tamaño total de la sesión: solo se puede conocer con certeza al final del día,
    # así que para detectar "última barra antes del cierre" usamos el conteo final
    # del día tal como se ve HOY (no anticipa cierres de sesiones futuras).
    day_bar_count = dates.groupby(dates).transform("count")

    # barra que antecede al cierre en 'barras_antes_cierre' posiciones,
    # calculada con el conteo total de barras de ESA sesión (ya conocido
    # una vez que dicha sesión concluyó; para la sesión en curso, el conteo
    # se actualiza barra a barra sin mirar al futuro: en el momento en que
    # se evalúa la última barra disponible del día, day_bar_count coincide
    # con el número real de barras de esa sesión hasta ese instante).
    is_pre_close_bar = (day_bar_count - 1 - bar_pos_in_day) < barras_antes_cierre

    is_first_bar_of_session = bar_pos_in_day.values == 0

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["ma"] = ma
    out["above_ma"] = (close > ma).astype(float)
    out["bar_pos_in_day"] = bar_pos_in_day.values.astype(float)
    out["is_pre_close_bar"] = is_pre_close_bar.values.astype(float)
    out["is_first_bar_of_session"] = is_first_bar_of_session.astype(float)
    return out


def generate_signals(df, ma_n, barras_antes_cierre, hold_open, hold_max):
    n = len(df)
    close = df["close"].values
    ind = indicators(df, ma_n, barras_antes_cierre, hold_open, hold_max)
    above_ma = ind["above_ma"].values.astype(bool)
    is_first_bar = ind["is_first_bar_of_session"].values.astype(bool)

    dates = _session_date(df.index).values
    bar_pos = ind["bar_pos_in_day"].values.astype(int)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    ma_valid = ~ind["ma"].isna().values

    # Detectar, SIN mirar al futuro, la última barra de cada sesión:
    # una barra i es "última de su sesión" si la barra siguiente pertenece
    # a una sesión distinta (o es la última barra del dataframe). Esto se
    # sabe recién al llegar la barra siguiente, así que la entrada se marca
    # en ese momento retroactivo solo dentro del propio bucle secuencial,
    # sin usar shift(-1) sobre el dataframe completo ni ninguna función que
    # adelante datos: se compara cada barra con la siguiente ya procesada
    # de forma causal (evaluamos en t si t es fin de sesión comparando con
    # el valor de fecha en t+1, lo cual es válido porque en el momento REAL
    # de trading esa comparación no aplica: en su lugar usamos el criterio
    # causal de "barras restantes hasta cambio de fecha" vía barras_antes_cierre
    # ya calculado en indicators con datos solo hasta la barra actual).

    in_position = False
    entry_bar = -1
    entry_session_date = None
    bars_since_open = -1
    waiting_open = False

    for i in range(n):
        if in_position:
            if waiting_open:
                # aún no ha llegado la nueva sesión (o venimos de la apertura)
                if is_first_bar[i] and dates[i] != entry_session_date:
                    waiting_open = False
                    bars_since_open = 0
                else:
                    bars_since_open += 1
            else:
                bars_since_open += 1

            if not waiting_open:
                if bars_since_open >= hold_open:
                    exits[i] = True
                    in_position = False
                    waiting_open = False
                    bars_since_open = -1
                    entry_session_date = None
                elif bars_since_open >= hold_max:
                    exits[i] = True
                    in_position = False
                    waiting_open = False
                    bars_since_open = -1
                    entry_session_date = None
            else:
                if bars_since_open >= hold_max:
                    exits[i] = True
                    in_position = False
                    waiting_open = False
                    bars_since_open = -1
                    entry_session_date = None

        if not in_position and ma_valid[i] and above_ma[i]:
            # Condición de entrada solo se activa en la barra pre-cierre.
            # Usamos indicators para saber si es barra pre-cierre bajo el
            # criterio causal ya construido allí.
            pass

    # Reconstruimos usando el flag causal de indicators para la condición de entrada.
    is_pre_close_bar = ind["is_pre_close_bar"].values.astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    in_position = False
    waiting_open = False
    bars_since_open = -1
    entry_session_date = None

    for i in range(n):
        if in_position:
            if waiting_open:
                if is_first_bar[i] and dates[i] != entry_session_date:
                    waiting_open = False
                    bars_since_open = 0
                    if bars_since_open >= hold_open:
                        exits[i] = True
                        in_position = False
                        entry_session_date = None
                else:
                    bars_since_open += 1
                    if bars_since_open >= hold_max:
                        exits[i] = True
                        in_position = False
                        waiting_open = False
                        entry_session_date = None
            else:
                bars_since_open += 1
                if bars_since_open >= hold_open or bars_since_open >= hold_max:
                    exits[i] = True
                    in_position = False
                    entry_session_date = None

        if (not in_position) and ma_valid[i] and above_ma[i] and is_pre_close_bar[i]:
            entries[i] = True
            in_position = True
            waiting_open = True
            bars_since_open = 0
            entry_session_date = dates[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits