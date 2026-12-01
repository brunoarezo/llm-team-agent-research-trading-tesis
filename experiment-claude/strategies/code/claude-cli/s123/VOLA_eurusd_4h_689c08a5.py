import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_rango": (5, 20, "int"),
    "ventana_larga": (20, 80, "int"),
    "factor_expansion": (1.1, 2.5, "float"),
    "fraccion_neto": (0.1, 0.6, "float"),
    "hold_max_barras": (3, 20, "int"),
}


def indicators(df, ventana_rango, ventana_larga, factor_expansion, fraccion_neto, hold_max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max = high.rolling(ventana_rango).max()
    roll_min = low.rolling(ventana_rango).min()
    rango_reciente = roll_max - roll_min

    mediana_rango = rango_reciente.rolling(ventana_larga).median()

    # Retorno neto acumulado en la misma ventana y en las mismas unidades
    # (precio absoluto) que rango_reciente, para que la comparacion sea
    # coherente y no se anule por una mezcla de unidades.
    retorno_neto = close.diff(ventana_rango)

    punto_medio = (roll_max + roll_min) / 2.0
    tercio_inferior = roll_min + rango_reciente / 3.0

    ratio_expansion = rango_reciente / mediana_rango.replace(0, np.nan)
    ratio_neto = retorno_neto.abs() / rango_reciente.replace(0, np.nan)
    posicion_relativa = (close - roll_min) / rango_reciente.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango_reciente"] = rango_reciente
    out["mediana_rango"] = mediana_rango
    out["retorno_neto"] = retorno_neto
    out["punto_medio"] = punto_medio
    out["tercio_inferior"] = tercio_inferior
    out["ratio_expansion"] = ratio_expansion
    out["ratio_neto"] = ratio_neto
    out["posicion_relativa"] = posicion_relativa
    return out


def generate_signals(df, ventana_rango, ventana_larga, factor_expansion, fraccion_neto, hold_max_barras):
    ind = indicators(df, ventana_rango, ventana_larga, factor_expansion, fraccion_neto, hold_max_barras)
    close = df["close"]

    cond_expansion = ind["rango_reciente"] > (factor_expansion * ind["mediana_rango"])
    cond_sin_desplazamiento = ind["retorno_neto"].abs() < (fraccion_neto * ind["rango_reciente"])
    cond_tercio_inferior = close <= ind["tercio_inferior"]

    entradas_crudas = (cond_expansion & cond_sin_desplazamiento & cond_tercio_inferior).fillna(False)
    punto_medio = ind["punto_medio"]

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    idx_entrada = -1
    objetivo = np.nan

    entradas_arr = entradas_crudas.to_numpy()
    close_arr = close.to_numpy()
    objetivo_arr = punto_medio.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                en_posicion = True
                idx_entrada = i
                objetivo = objetivo_arr[i]
                entradas.iloc[i] = True
        else:
            barras_transcurridas = i - idx_entrada
            objetivo_valido = not math.isnan(objetivo)
            alcanzo_objetivo = objetivo_valido and (close_arr[i] >= objetivo)
            supero_hold = barras_transcurridas >= hold_max_barras
            if alcanzo_objetivo or supero_hold:
                salidas.iloc[i] = True
                en_posicion = False
                idx_entrada = -1
                objetivo = np.nan

    return entradas, salidas