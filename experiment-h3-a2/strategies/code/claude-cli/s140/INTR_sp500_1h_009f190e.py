import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (12, 23, "int"),
    "hora_salida": (5, 16, "int"),
    "max_caida": (0.01, 0.10, "float"),
}


def _bloques_horarios(df):
    """Construye las series base (hora, día de semana, clave de día) usadas
    tanto por indicators() como por generate_signals(), garantizando que
    ambas funciones vean exactamente los mismos valores."""
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)  # lunes=0 ... viernes=4
    day_key = idx.normalize()
    return hour, dow, day_key


def indicators(df, hora_cierre, hora_salida, max_caida):
    hour, dow, day_key = _bloques_horarios(df)

    # Apertura de la primera barra de cada día de trading (causal: el valor
    # de la primera barra del día ya ocurrió antes que cualquier otra barra
    # del mismo día).
    day_open = df.groupby(day_key)["open"].transform("first")

    # Retorno acumulado de la sesión en curso hasta la barra actual.
    session_return = df["close"] / day_open - 1.0

    # Bandera candidata a "barra de cierre de viernes": viernes y hora ya
    # alcanzó o superó hora_cierre.
    cond_close = (dow == 4) & (hour >= hora_cierre)
    # Nos quedamos solo con la PRIMERA barra del día que cumple la condición
    # (cumsum es causal: solo usa barras pasadas y la actual del mismo día).
    friday_close_flag = (cond_close & (cond_close.groupby(day_key).cumsum() == 1)).astype(float)

    # Bandera candidata a "barra de salida": lunes a jueves (para cubrir el
    # caso de lunes festivo, cae al primer día hábil siguiente) y hora ya
    # alcanzó o superó hora_salida.
    cond_exit = dow.isin([0, 1, 2, 3]) & (hour >= hora_salida)
    monday_exit_flag = (cond_exit & (cond_exit.groupby(day_key).cumsum() == 1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["session_return"] = session_return
    out["friday_close_flag"] = friday_close_flag
    out["monday_exit_flag"] = monday_exit_flag
    out["max_caida_umbral"] = -float(max_caida)
    return out


def generate_signals(df, hora_cierre, hora_salida, max_caida):
    ind = indicators(df, hora_cierre, hora_salida, max_caida)

    filtro_no_panico = ind["session_return"] > (-max_caida)

    entries = (ind["friday_close_flag"] > 0) & filtro_no_panico
    exits = ind["monday_exit_flag"] > 0

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits