import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lb": (15, 100, "int"),
    "z_entrada": (0.3, 2.0, "float"),
    "z_salida": (-0.5, 0.6, "float"),
    "stop_canal": (5, 25, "int"),
}


def indicators(df, lb, z_entrada, z_salida, stop_canal):
    close = df["close"]
    log_close = np.log(close)

    # Retorno acumulado de lb barras (usando solo datos pasados, barras cerradas)
    r = log_close - log_close.shift(lb)

    # Retornos log barra a barra
    ret_1 = log_close.diff()

    # Desviación típica de los retornos de las últimas lb barras, escalada por sqrt(lb)
    s = ret_1.rolling(window=lb, min_periods=lb).std(ddof=0) * math.sqrt(lb)

    # Señal z-score de momentum normalizado por volatilidad
    z = r / s.replace(0.0, np.nan)

    # Mínimo de canal para el stop (excluye la barra actual: se compara con el shift(1))
    canal_min = close.rolling(window=stop_canal, min_periods=stop_canal).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["s"] = s
    out["z"] = z
    out["canal_min"] = canal_min
    return out


def generate_signals(df, lb, z_entrada, z_salida, stop_canal):
    ind = indicators(df, lb, z_entrada, z_salida, stop_canal)
    z = ind["z"]
    canal_min = ind["canal_min"]
    close = df["close"]

    valid = z.notna() & canal_min.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    for i in range(len(df)):
        if not valid.iloc[i]:
            continue

        zi = z.iloc[i]
        ci = close.iloc[i]
        cmin = canal_min.iloc[i]

        if not in_position:
            if zi > z_entrada:
                entries.iloc[i] = True
                in_position = True
        else:
            if (zi < z_salida) or (ci < cmin):
                exits.iloc[i] = True
                in_position = False

    return entries, exits