import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (10, 100, "int"),
    "hora_entrada": (0, 20, "int"),
    "hora_salida": (0, 20, "int"),
    "max_barras": (10, 60, "int"),
}


def indicators(df, n_tendencia, hora_entrada, hora_salida, max_barras):
    close = df["close"]
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    idx = df.index
    dia_semana = pd.Series(idx.dayofweek, index=idx)
    hora = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["dia_semana"] = dia_semana
    out["hora"] = hora
    out["por_encima_sma"] = (close > sma_tendencia).astype(float)
    return out


def generate_signals(df, n_tendencia, hora_entrada, hora_salida, max_barras):
    close = df["close"]
    idx = df.index

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    dia_semana = pd.Series(idx.dayofweek, index=idx)
    hora = pd.Series(idx.hour, index=idx)

    es_lunes_entrada = (dia_semana == 0) & (hora >= hora_entrada)
    es_viernes_salida = (dia_semana == 4) & (hora >= hora_salida)

    # Solo la primera barra del lunes que cumple la condición de hora (barra ya cerrada)
    primera_barra_lunes = es_lunes_entrada & (~es_lunes_entrada.shift(1, fill_value=False))
    # Primera barra del viernes que cumple la condición de hora
    primera_barra_viernes = es_viernes_salida & (~es_viernes_salida.shift(1, fill_value=False))

    tendencia_alcista = close > sma_tendencia

    entradas_crudas = primera_barra_lunes & tendencia_alcista

    n = len(df)
    entradas = pd.Series(False, index=idx)
    salidas = pd.Series(False, index=idx)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_crudas.values
    salida_viernes_arr = primera_barra_viernes.values
    tendencia_arr = tendencia_alcista.values

    entradas_out = np.zeros(n, dtype=bool)
    salidas_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                entradas_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            ruptura_tendencia = not tendencia_arr[i]
            fin_semana = salida_viernes_arr[i]
            limite_tiempo = barras_en_posicion >= max_barras

            if fin_semana or ruptura_tendencia or limite_tiempo:
                salidas_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_out, index=idx)
    salidas = pd.Series(salidas_out, index=idx)

    return entradas, salidas