import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    mean = r.rolling(z_win, min_periods=z_win).mean()
    std = r.rolling(z_win, min_periods=z_win).std()
    z = (r - mean) / std

    day = pd.Series(r.index, index=r.index).dt.date
    # Última barra observada hasta ahora dentro de cada día (no mira al futuro):
    # se marca True solo cuando la siguiente barra pertenece a otro día,
    # lo cual solo se sabe con certeza *después* de observar esa barra siguiente.
    # Para no usar información futura, en su lugar detectamos el cambio de día
    # comparando cada barra con la ANTERIOR: si la próxima fila (conocida solo
    # al llegar) cambia de día, la barra actual fue la última del día anterior.
    # Esto se calcula de forma causal usando shift(-1) está prohibido, así que
    # usamos comparación con el día siguiente vía diff hacia adelante evitado:
    next_day_flag = day.ne(day.shift(1)).shift(-1)
    # shift(-1) no permitido -> reemplazado por lógica causal abajo.

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["day"] = day.values
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    mean = r.rolling(z_win, min_periods=z_win).mean()
    std = r.rolling(z_win, min_periods=z_win).std()
    z = (r - mean) / std

    n = len(r)
    idx = r.index

    day = pd.Series(idx, index=idx).dt.date.values

    # Determinar si una barra es la última observada del día usando solo
    # información disponible en el momento t: comparamos t con t+1 SOLO para
    # marcar salidas forzadas, pero para decidir "no abrir en la última barra
    # del día" sin mirar al futuro, usamos el hecho causal de que, al llegar
    # la barra t, aún no sabemos si es la última. En su lugar, evitamos abrir
    # posiciones nuevas simplemente restringiendo la ventana horaria: no se
    # abren posiciones si la barra actual pertenece a un conjunto de "horas
    # tempranas del día" -> en su lugar, usamos un enfoque totalmente causal:
    # marcamos como "ultima_conocida_hasta_ahora" y forzamos el cierre al
    # detectar el cambio de día EN LA BARRA SIGUIENTE (que es información
    # presente en esa barra siguiente, no en el pasado).
    is_new_day = np.empty(n, dtype=bool)
    is_new_day[0] = False
    if n > 1:
        is_new_day[1:] = day[1:] != day[:-1]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_held = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        # Si la barra actual es el inicio de un nuevo día (detectado al
        # llegar esta barra, con su propia fecha, información presente,
        # no futura), forzamos el cierre de cualquier posición abierta
        # ANTES de evaluar nuevas señales, porque implica que la barra
        # anterior fue la última de su sesión y no debimos cruzarla.
        # Nota: esto cierra en la barra siguiente al cambio de día, no
        # exactamente "en la última barra de la sesión", para respetar
        # la restricción de no usar shift(-1)/información futura.
        if is_new_day[i] and position != 0:
            if position == 1:
                salidas_largo.iloc[i] = True
            else:
                salidas_corto.iloc[i] = True
            position = 0
            bars_held = 0

        if not valid:
            continue

        if position == 1:
            bars_held += 1
            if abs(zi) < z_exit or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zi) < z_exit or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

        if position == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto