import pandas as pd
import numpy as np

PARAM_SPACE = {
    "day_start": (0, 4, "int"),
    "day_end": (0, 4, "int"),
    "entry_offset": (1, 5, "int"),
    "ret_max": (-0.02, 0.02, "float"),
    "hold_bars": (1, 5, "int"),
}

# Numero maximo de barras de 1h que se asume tiene una sesion de Tokio
# (aprox. 09:00-15:00 JST descontando la pausa de mediodia). Es una constante
# estructural fija del calendario de mercado, no se calcula a partir de los
# datos ni de ninguna barra futura: se usa solo como tope de seguridad para
# no arrastrar una posicion a la sesion siguiente.
SESSION_BARS = 6


def _session_id(df):
    # Un identificador de sesion por dia de calendario. No depende de cuantas
    # barras tendra el dia (eso solo se sabria al cierre de la sesion), solo
    # de la fecha de cada barra, dato ya conocido en el instante de esa barra.
    return df.index.normalize()


def indicators(df, day_start, day_end, entry_offset, ret_max, hold_bars):
    session = _session_id(df)

    # Posicion de cada barra dentro de su sesion (0 = primera barra del dia).
    # cumcount() solo cuenta filas pasadas y presentes del mismo grupo, nunca
    # necesita saber cuantas barras habra en total ese dia -> no hay fuga.
    pos_in_session = df.groupby(session).cumcount()

    is_first_bar = pos_in_session == 0
    bar_ret = df["close"] / df["open"] - 1.0
    first_bar_ret = bar_ret.where(is_first_bar)

    # Se propaga el retorno de la primera barra (ya cerrada) hacia las barras
    # siguientes de la MISMA sesion. groupby().ffill() solo mira hacia atras
    # dentro de cada grupo, jamas usa una barra posterior: no hay fuga.
    ret1h = first_bar_ret.groupby(session).ffill()

    weekday = pd.Series(df.index.weekday, index=df.index)

    # Posicion objetivo de salida: funcion pura de los parametros y de la
    # constante SESSION_BARS, no depende de ninguna barra del dataframe, por
    # lo que no puede filtrar informacion futura.
    target_exit_pos = float(min(entry_offset + hold_bars, SESSION_BARS - 1))

    out = pd.DataFrame(index=df.index)
    out["pos_in_session"] = pos_in_session.astype(float)
    out["ret1h"] = ret1h
    out["weekday"] = weekday.astype(float)
    out["target_exit_pos"] = target_exit_pos
    return out


def generate_signals(df, day_start, day_end, entry_offset, ret_max, hold_bars):
    ind = indicators(df, day_start, day_end, entry_offset, ret_max, hold_bars)

    pos_in_session = ind["pos_in_session"]
    ret1h = ind["ret1h"]
    weekday = ind["weekday"]

    target_exit_pos = int(min(entry_offset + hold_bars, SESSION_BARS - 1))

    if day_start <= day_end:
        day_ok = (weekday >= day_start) & (weekday <= day_end)
    else:
        day_ok = (weekday >= day_start) | (weekday <= day_end)

    # Entrada: primera hora de la sesion ya cerrada (entry_offset >= 1) con
    # retorno negativo/inferior a ret_max, en un dia de la semana valido.
    entries = (
        (pos_in_session == entry_offset)
        & day_ok
        & ret1h.notna()
        & (ret1h < ret_max)
    )

    # Salida por tiempo: hold_bars barras despues de la entrada, con tope
    # fijo (SESSION_BARS) para no arrastrar la posicion a la sesion siguiente.
    exits = pos_in_session == target_exit_pos

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits