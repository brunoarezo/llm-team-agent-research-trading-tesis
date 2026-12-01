import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 22, "int"),
    "k_rango": (0.6, 1.4, "float"),
    "n_rango": (10, 60, "int"),
    "hold_bars": (48, 72, "int"),
}


def indicators(df, hora_cierre, k_rango, n_rango, hold_bars):
    rango = df["high"] - df["low"]
    rango_medio = rango.rolling(n_rango).mean()
    minimo_n = df["low"].rolling(n_rango).min()

    es_viernes = df.index.dayofweek == 4
    es_hora_cierre = df.index.hour == hora_cierre
    es_ultima_del_dia = (df.index.hour == hora_cierre)

    dia = df.index.normalize()
    marca_dia_hora = pd.Series(
        np.where(es_viernes & es_ultima_del_dia, 1.0, 0.0), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio_n"] = rango_medio
    out["minimo_n"] = minimo_n
    out["ratio_rango"] = rango / rango_medio
    out["marca_barra_candidata"] = marca_dia_hora
    return out


def generate_signals(df, hora_cierre, k_rango, n_rango, hold_bars):
    ind = indicators(df, hora_cierre, k_rango, n_rango, hold_bars)

    es_viernes = df.index.dayofweek == 4
    es_hora_cierre = df.index.hour == hora_cierre

    rango_bajo = ind["rango"] < (k_rango * ind["rango_medio_n"])
    cierre_sobre_minimo = df["close"] > ind["minimo_n"]

    datos_validos = ind["rango_medio_n"].notna() & ind["minimo_n"].notna()

    condicion_entrada = (
        es_viernes
        & es_hora_cierre
        & rango_bajo
        & cierre_sobre_minimo
        & datos_validos
    )

    entradas = condicion_entrada.fillna(False)
    entradas = entradas.reindex(df.index, fill_value=False)

    n = len(df)
    idx_entradas = np.flatnonzero(entradas.to_numpy())
    salidas_arr = np.zeros(n, dtype=bool)

    for i in idx_entradas:
        j = i + hold_bars
        if j < n:
            salidas_arr[j] = True

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas