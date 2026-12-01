import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 22, "int"),      # hora UTC de la barra de entrada del viernes
    "hora_salida": (2, 18, "int"),        # hora UTC minima de la barra de salida el lunes
    "hold_max": (5, 72, "int"),           # barras maximas en posicion si no aparece la hora de salida (festivo)
    "umbral_retorno": (-0.02, 0.02, "float"),  # retorno maximo permitido de la sesion del viernes hasta la barra de entrada
}


def indicators(df, hora_entrada, hora_salida, hold_max, umbral_retorno):
    idx = df.index

    hour = pd.Series(idx.hour, index=idx)
    dayofweek = pd.Series(idx.dayofweek, index=idx)  # lunes=0 ... viernes=4

    # Retorno acumulado de la sesion (desde la apertura del primer bar del dia
    # hasta el cierre de la barra actual). Solo usa el open del primer bar del
    # dia -que ya ocurrio antes que la barra actual- y el close de la barra
    # actual, por lo que no hay fuga de informacion futura.
    date_key = pd.Series(idx.date, index=idx)
    day_open = df.groupby(date_key)["open"].transform("first")
    session_return = (df["close"] - day_open) / day_open

    out = pd.DataFrame(
        {
            "hour": hour,
            "dayofweek": dayofweek,
            "session_return": session_return,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, hold_max, umbral_retorno):
    ind = indicators(df, hora_entrada, hora_salida, hold_max, umbral_retorno)

    hour_arr = ind["hour"].values
    dow_arr = ind["dayofweek"].values
    session_return_arr = ind["session_return"].values

    n = len(df)

    # Condicion de entrada: barra del viernes en la hora objetivo, con el
    # retorno de la sesion (hasta esa barra, ya cerrada) por debajo del umbral,
    # es decir, presion de descarga ya materializada.
    is_friday_entry = (dow_arr == 4) & (hour_arr == hora_entrada)
    entry_condition = is_friday_entry & (session_return_arr <= umbral_retorno)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            is_monday_exit = (dow_arr[i] == 0) and (hour_arr[i] >= hora_salida)
            if is_monday_exit or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and entry_condition[i]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits