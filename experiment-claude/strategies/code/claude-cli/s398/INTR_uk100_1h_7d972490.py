import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "umbral_retorno_dia": (-0.02, 0.01, "float"),
    "hold_barras": (1, 5, "int"),
}


def indicators(df, hora_entrada, umbral_retorno_dia, hold_barras):
    close = df["close"]
    dia = df.index.normalize()

    # Retorno acumulado del día hasta la barra actual (inclusive), usando
    # solo barras ya cerradas: close actual vs close de apertura del día
    # (primer close observado del día, que corresponde a la primera barra
    # cerrada de la sesión).
    primer_close_dia = close.groupby(dia).transform("first")
    retorno_dia_acum = (close / primer_close_dia) - 1.0

    out = pd.DataFrame(index=df.index)
    out["retorno_dia_acum"] = retorno_dia_acum
    out["hora"] = df.index.hour
    out["dia"] = dia
    return out


def generate_signals(df, hora_entrada, umbral_retorno_dia, hold_barras):
    ind = indicators(df, hora_entrada, umbral_retorno_dia, hold_barras)
    n = len(df)

    hora = ind["hora"].to_numpy()
    retorno_dia_acum = ind["retorno_dia_acum"].to_numpy()
    dia = ind["dia"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Condición de entrada: barra horaria que cierra a `hora_entrada`,
    # con retorno acumulado del día hasta esa barra por debajo del umbral.
    candidato_entrada = (hora == hora_entrada) & (retorno_dia_acum < umbral_retorno_dia)

    i = 0
    while i < n:
        if candidato_entrada[i]:
            entries[i] = True
            dia_entrada = dia[i]

            # Buscar la primera barra del día hábil siguiente (reapertura).
            j = i + 1
            while j < n and dia[j] == dia_entrada:
                j += 1

            if j < n:
                # j es el índice de la primera barra del día siguiente.
                idx_salida = j + (hold_barras - 1)
                if idx_salida >= n:
                    idx_salida = n - 1
                exits[idx_salida] = True
                i = idx_salida + 1
                continue
            else:
                # No hay más barras disponibles tras la entrada: salir en
                # la última barra disponible (salida incondicional).
                exits[n - 1] = True
                i = n
                continue
        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits