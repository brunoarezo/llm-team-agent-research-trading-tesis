import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (10, 16, "int"),
    "hora_salida": (0, 6, "int"),
    "skip_dd": (0.5, 5.0, "float"),
    "hold_max": (2, 8, "int"),
}


def indicators(df, hora_cierre, hora_salida, skip_dd, hold_max):
    hora = df.index.hour
    dia = df.index.normalize()

    dia_cambia = dia.to_series(index=df.index).ne(
        dia.to_series(index=df.index).shift(1)
    )
    dia_cambia.iloc[0] = True

    open_dia = df["open"].groupby(dia).transform("first")
    ret_sesion = (df["close"] / open_dia) - 1.0

    es_cierre_candidata = pd.Series(hora <= hora_cierre, index=df.index)
    es_apertura_candidata = pd.Series(hora >= hora_salida, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["dia_cambia"] = dia_cambia.astype(int)
    out["ret_sesion"] = ret_sesion
    out["es_cierre_candidata"] = es_cierre_candidata.astype(int)
    out["es_apertura_candidata"] = es_apertura_candidata.astype(int)
    out["hora"] = hora
    return out


def generate_signals(df, hora_cierre, hora_salida, skip_dd, hold_max):
    ind = indicators(df, hora_cierre, hora_salida, skip_dd, hold_max)

    dia = df.index.normalize()
    dia_series = dia.to_series(index=df.index)
    dia_cambia = dia_series.ne(dia_series.shift(1))
    dia_cambia.iloc[0] = True

    hora = ind["hora"].values
    es_cierre_candidata = ind["es_cierre_candidata"].astype(bool).values
    es_apertura_candidata = ind["es_apertura_candidata"].astype(bool).values
    ret_sesion = ind["ret_sesion"].values
    dia_cambia_arr = dia_cambia.values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Para cada día, la barra de "cierre de sesión" es la última barra del día
    # cuya hora sea <= hora_cierre. Se detecta comparando con la siguiente barra:
    # es candidata a cierre y (es el final del array, o cambia de día en la
    # siguiente barra, o la siguiente barra ya no es candidata a cierre).
    for i in range(n):
        if not es_cierre_candidata[i]:
            continue
        es_ultima_del_dia = False
        if i == n - 1:
            es_ultima_del_dia = True
        else:
            if dia_cambia_arr[i + 1]:
                es_ultima_del_dia = True
            elif not es_cierre_candidata[i + 1]:
                es_ultima_del_dia = True
        if not es_ultima_del_dia:
            continue
        # Filtro de desplome intradía: no entrar si el retorno de la sesión
        # hasta este cierre es peor que -skip_dd%.
        if ret_sesion[i] < -(skip_dd / 100.0):
            continue
        entries[i] = True

    # Para cada entrada, buscar la salida: la primera barra de 4h del día
    # hábil siguiente (dia_cambia True respecto a la entrada) cuya hora sea
    # >= hora_salida. Si no se encuentra en hold_max barras, salida forzosa.
    for i in range(n):
        if not entries[i]:
            continue
        limite = min(n - 1, i + int(hold_max))
        salida_idx = None
        dia_siguiente_visto = False
        for j in range(i + 1, limite + 1):
            if dia_cambia_arr[j]:
                dia_siguiente_visto = True
            if dia_siguiente_visto and es_apertura_candidata[j]:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits[salida_idx] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits