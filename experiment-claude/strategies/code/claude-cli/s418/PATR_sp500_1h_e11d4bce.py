import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_debil": (0.0005, 0.02, "float"),
    "umbral_panico": (0.01, 0.08, "float"),
    "n_barras_extra": (0, 2, "int"),
}

# Horas fijas de la sesion regular de EE.UU. para barras de 1h (hora de apertura
# de cada barra). Son una propiedad fija del calendario de mercado, no un
# parametro ajustable: no dependen de datos futuros ni de conteos del dia.
_HORA_PRIMERA_BARRA = 9    # barra que abre la sesion (ej. 9:xx-10:xx)
_HORA_PENULTIMA_BARRA = 14  # penultima barra de la sesion regular
_HORA_ULTIMA_BARRA = 15     # ultima barra de la sesion regular (cierre de mercado)


def _dia_calendario(index):
    return index.normalize()


def _construir_series_base(df):
    idx = df.index
    horas = idx.hour

    es_primera = pd.Series(horas == _HORA_PRIMERA_BARRA, index=idx)
    es_penultima = pd.Series(horas == _HORA_PENULTIMA_BARRA, index=idx)
    es_ultima = pd.Series(horas == _HORA_ULTIMA_BARRA, index=idx)
    en_sesion = pd.Series(
        (horas >= _HORA_PRIMERA_BARRA) & (horas <= _HORA_ULTIMA_BARRA), index=idx
    )

    dia = _dia_calendario(idx)

    # Open de la primera barra de la sesion, propagado hacia adelante SOLO
    # dentro del mismo dia (ffill: usa unicamente valores ya conocidos, nunca
    # futuros). Antes de que ocurra la primera barra del dia, queda NaN.
    open_primera = df["open"].where(es_primera)
    open_sesion_dia = open_primera.groupby(dia).ffill()

    # ret_dia solo tiene sentido (y solo se usa) en la barra penultima, y se
    # calcula con el close de esa misma barra ya cerrada y el open ya
    # conocido de la primera barra del dia: nada futuro.
    ret_dia = df["close"] / open_sesion_dia - 1.0

    # Rango de cada barra dentro de la ventana de sesion, y maximo ACUMULADO
    # (cummax) dentro del dia hasta e incluyendo la barra actual. cummax es
    # estrictamente causal: en la fila t solo usa filas <= t del mismo dia.
    rango = df["high"] - df["low"]
    rango_sesion = rango.where(en_sesion)
    rango_cummax = rango_sesion.groupby(dia).cummax()

    return {
        "es_primera": es_primera,
        "es_penultima": es_penultima,
        "es_ultima": es_ultima,
        "en_sesion": en_sesion,
        "open_sesion_dia": open_sesion_dia,
        "ret_dia": ret_dia,
        "rango": rango,
        "rango_cummax": rango_cummax,
    }


def indicators(df, umbral_debil, umbral_panico, n_barras_extra):
    base = _construir_series_base(df)

    out = pd.DataFrame(index=df.index)
    out["open_sesion_dia"] = base["open_sesion_dia"]
    out["ret_dia"] = base["ret_dia"]
    out["rango"] = base["rango"]
    out["rango_cummax_sesion"] = base["rango_cummax"]
    # Distancias continuas a los umbrales, utiles para diagnosticar el uso
    # de los parametros sin colapsar aun en booleanos.
    out["dist_umbral_debil"] = base["ret_dia"] - (-umbral_debil)
    out["dist_umbral_panico"] = base["ret_dia"] - (-umbral_panico)
    out["margen_expansion"] = base["rango_cummax"] - base["rango"]
    # n_barras_extra no transforma ninguna serie continua (solo desplaza en
    # el tiempo el punto de salida), se declara igualmente para respetar la
    # firma comun con generate_signals.
    out["n_barras_extra_const"] = float(n_barras_extra)

    return out


def generate_signals(df, umbral_debil, umbral_panico, n_barras_extra):
    base = _construir_series_base(df)

    ret_dia = base["ret_dia"]
    rango = base["rango"]
    rango_cummax = base["rango_cummax"]
    es_penultima = base["es_penultima"]

    cond_vendedor = ret_dia < -umbral_debil
    cond_no_panico = ret_dia > -umbral_panico
    # "no es la mayor de la ventana del dia (hasta ahora)": si su rango es
    # estrictamente menor que el maximo acumulado del dia (que la incluye),
    # entonces no es ella la que fija ese maximo.
    cond_no_expansion = rango < rango_cummax

    condicion_entrada = (
        es_penultima & cond_vendedor & cond_no_panico & cond_no_expansion
    )
    entries = condicion_entrada.fillna(False).astype(bool)

    # Salida: cierre de la ultima barra de la ventana (1 barra despues de la
    # penultima) mas n_barras_extra barras adicionales. Es un desplazamiento
    # hacia ADELANTE (shift positivo) de una senal ya conocida (la entrada),
    # por lo que la barra de salida futura se marca usando informacion pasada
    # (la propia entrada), nunca al reves.
    desplazamiento = 1 + int(n_barras_extra)
    exits = entries.shift(desplazamiento).fillna(False).astype(bool)

    return entries, exits