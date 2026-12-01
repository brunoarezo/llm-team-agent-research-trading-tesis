import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_arrastre": (4, 24, "int"),      # nº de barras 4h cerradas que forman el tramo bajista de referencia (jue-vie)
    "p_umbral": (0.5, 0.95, "float"),  # percentil mínimo (sobre |retornos| históricos) que debe superar el arrastre
    "n_semanas": (26, 104, "int"),     # ventana en semanas usada para construir la distribución de percentiles
    "d_entrada": (0, 1, "int"),        # 0 = lunes, 1 = martes (coincide con index.dayofweek)
    "d_salida": (0, 1, "int"),         # 0 = miércoles, 1 = jueves
}

_BARS_PER_DAY = 6   # barras 4h por día de sesión (24h / 4h)
_BARS_PER_WEEK = _BARS_PER_DAY * 5


def _dia_de_semana(df):
    return pd.Series(df.index.dayofweek, index=df.index)


def _primera_barra_del_dia(df):
    fecha = pd.Series(df.index.date, index=df.index)
    return fecha.ne(fecha.shift(1))


def indicators(df, n_arrastre, p_umbral, n_semanas, d_entrada, d_salida):
    close = df["close"]
    high = df["high"]

    # Retorno del tramo bajista de referencia: n_arrastre barras cerradas
    # justo antes de la barra actual (nunca incluye la barra en curso).
    ret_arrastre = close.shift(1) / close.shift(1 + n_arrastre) - 1.0
    abs_ret_arrastre = ret_arrastre.abs()

    ventana = int(n_semanas * _BARS_PER_WEEK)
    min_obs = max(20, n_arrastre * 4)
    umbral_percentil = abs_ret_arrastre.rolling(
        window=ventana, min_periods=min_obs
    ).quantile(p_umbral)

    # Máximo del tramo bajista de referencia, usado luego como nivel de
    # invalidación temprana de la posición.
    ref_max_bajista = high.shift(1).rolling(window=n_arrastre, min_periods=n_arrastre).max()

    margen_umbral = abs_ret_arrastre - umbral_percentil

    out = pd.DataFrame(index=df.index)
    out["ret_arrastre"] = ret_arrastre
    out["abs_ret_arrastre"] = abs_ret_arrastre
    out["umbral_percentil"] = umbral_percentil
    out["margen_umbral"] = margen_umbral
    out["ref_max_bajista"] = ref_max_bajista
    return out


def generate_signals(df, n_arrastre, p_umbral, n_semanas, d_entrada, d_salida):
    ind = indicators(df, n_arrastre, p_umbral, n_semanas, d_entrada, d_salida)

    dia_semana = _dia_de_semana(df)
    primera_barra = _primera_barra_del_dia(df)

    # d_entrada 0/1 ya coincide con dayofweek de lunes(0)/martes(1).
    dia_entrada_objetivo = d_entrada
    # d_salida 0/1 -> miércoles(2)/jueves(3). Se sale al ABRIR el día
    # siguiente (jueves o viernes), lo que aproxima causalmente el cierre
    # de la última barra de d_salida sin usar información futura.
    dia_salida_objetivo = d_salida + 2
    dia_siguiente_a_salida = dia_salida_objetivo + 1

    condicion_entrada = (
        primera_barra
        & (dia_semana == dia_entrada_objetivo)
        & (ind["ret_arrastre"] < 0)
        & (ind["abs_ret_arrastre"] > ind["umbral_percentil"])
    )
    condicion_salida_calendario = primera_barra & (dia_semana == dia_siguiente_a_salida)

    high = df["high"].values
    cond_entrada_arr = condicion_entrada.to_numpy()
    cond_salida_cal_arr = condicion_salida_calendario.to_numpy()
    ref_max_arr = ind["ref_max_bajista"].to_numpy()

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    ref_max_actual = np.nan

    for i in range(n):
        if not en_posicion:
            if cond_entrada_arr[i]:
                entradas[i] = True
                en_posicion = True
                ref_max_actual = ref_max_arr[i]
        else:
            ruptura_alcista = (not np.isnan(ref_max_actual)) and (high[i] > ref_max_actual)
            if ruptura_alcista or cond_salida_cal_arr[i]:
                salidas[i] = True
                en_posicion = False
                ref_max_actual = np.nan

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits