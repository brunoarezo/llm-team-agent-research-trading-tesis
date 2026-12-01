import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hora_salida": (0, 23, "int"),
    "ret_n": (6, 48, "int"),
    "tp": (0.005, 0.06, "float"),
}


def indicators(df, hora_entrada, hora_salida, ret_n, tp):
    close = df["close"]

    ret_acum = close.pct_change(ret_n)

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # sábado=5, lunes=0

    es_barra_entrada = (dow == 5) & (hour == hora_entrada)
    es_barra_salida = (dow == 0) & (hour == hora_salida)

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["descuento"] = ret_acum < 0
    out["es_barra_entrada"] = es_barra_entrada
    out["es_barra_salida"] = es_barra_salida
    return out


def generate_signals(df, hora_entrada, hora_salida, ret_n, tp):
    ind = indicators(df, hora_entrada, hora_salida, ret_n, tp)
    close = df["close"]

    entries = ind["es_barra_entrada"] & ind["descuento"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan

    entries_arr = entries.to_numpy()
    salida_horaria_arr = ind["es_barra_salida"].to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_arr[i]:
                en_posicion = True
                precio_entrada = close_arr[i]
        else:
            ret_desde_entrada = (close_arr[i] / precio_entrada) - 1.0
            if salida_horaria_arr[i] or ret_desde_entrada >= tp:
                exits_arr[i] = True
                en_posicion = False
                precio_entrada = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits