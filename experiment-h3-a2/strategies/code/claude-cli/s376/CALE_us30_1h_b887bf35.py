import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "retroceso_barras": (3, 40, "int"),
    "hold_barras": (3, 60, "int"),
    "objetivo_barras": (3, 40, "int"),
}


def indicators(df, dia_entrada, retroceso_barras, hold_barras, objetivo_barras):
    close = df["close"]
    high = df["high"]

    retorno_retroceso = close.pct_change(retroceso_barras)

    dia_semana = pd.Series(df.index.dayofweek, index=df.index)

    maximo_objetivo = high.rolling(window=objetivo_barras, min_periods=objetivo_barras).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["retorno_retroceso"] = retorno_retroceso
    out["dia_semana"] = dia_semana
    out["maximo_objetivo"] = maximo_objetivo
    return out


def generate_signals(df, dia_entrada, retroceso_barras, hold_barras, objetivo_barras):
    ind = indicators(df, dia_entrada, retroceso_barras, hold_barras, objetivo_barras)

    close = df["close"]
    high = df["high"]
    n = len(df)

    dia_semana = ind["dia_semana"]
    retorno_retroceso = ind["retorno_retroceso"]
    maximo_objetivo = ind["maximo_objetivo"]

    es_primera_del_dia = dia_semana.ne(dia_semana.shift(1))

    condicion_entrada = (
        (dia_semana == dia_entrada)
        & es_primera_del_dia
        & (retorno_retroceso < 0)
    )
    condicion_entrada = condicion_entrada.fillna(False)

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    condicion_entrada_arr = condicion_entrada.to_numpy()
    maximo_objetivo_arr = maximo_objetivo.to_numpy()
    high_arr = high.to_numpy()

    en_posicion = False
    barra_entrada = -1
    nivel_objetivo = np.nan

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            tocar_objetivo = (not np.isnan(nivel_objetivo)) and (high_arr[i] > nivel_objetivo)
            cumplir_tenencia = barras_transcurridas >= hold_barras
            if tocar_objetivo or cumplir_tenencia:
                salidas[i] = True
                en_posicion = False
                barra_entrada = -1
                nivel_objetivo = np.nan
            continue

        if i > 0 and condicion_entrada_arr[i - 1]:
            entradas[i] = True
            en_posicion = True
            barra_entrada = i
            nivel_objetivo = maximo_objetivo_arr[i - 1]

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas