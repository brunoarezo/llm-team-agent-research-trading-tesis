import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.002, 0.02, "float"),
    "umbral_rango": (0.003, 0.025, "float"),
    "salida_barras": (0, 6, "int"),
}


def _dia_estructura(df):
    """
    Construye, de forma causal, la estructura de sesión intradía:
      - day_id: identificador entero de cada día de trading (orden de aparición).
      - bar_in_day: número de barra dentro del día (1 = apertura), causal (cumcount).
      - expected_len: longitud esperada de la sesión de HOY, estimada con la
        mediana de las longitudes de TODOS los días anteriores (shift(1) excluye
        el día actual). Así nunca se usa el número total de barras del propio día
        -que solo se conoce al cerrar la sesión- para decidir dentro de ese mismo día.
    """
    fechas = pd.Index(df.index.date)
    day_id_arr = pd.factorize(fechas, sort=False)[0]
    day_id = pd.Series(day_id_arr, index=df.index)

    bar_in_day = day_id.groupby(day_id).cumcount() + 1

    # longitud (num. de barras) de cada día, usando solo información de ESE día
    tam_dia = day_id.groupby(day_id).transform("size")
    tam_por_dia = tam_dia.groupby(day_id).first()  # una fila por día, en orden
    # estimación causal de la longitud esperada de hoy = mediana de días anteriores
    longitud_esperada_por_dia = tam_por_dia.expanding().median().shift(1)
    expected_len = day_id.map(longitud_esperada_por_dia)

    return day_id, bar_in_day, expected_len


def indicators(df, umbral_debilidad, umbral_rango, salida_barras):
    day_id, bar_in_day, expected_len = _dia_estructura(df)

    # apertura del día: primer valor del grupo, siempre anterior o igual a la fila actual -> causal
    open_dia = df.groupby(day_id)["open"].transform("first")

    # rango acumulado del día hasta la barra actual (expanding dentro del día) -> causal
    cum_high = df.groupby(day_id)["high"].cummax()
    cum_low = df.groupby(day_id)["low"].cummin()
    rango_acumulado_ratio = (cum_high - cum_low) / df["close"]

    ret_dia = df["close"] / open_dia - 1.0

    es_penultima = (bar_in_day == (expected_len - 1)).fillna(False)
    es_ultima = (bar_in_day == expected_len).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["day_id"] = day_id
    out["bar_in_day"] = bar_in_day
    out["expected_len"] = expected_len
    out["ret_dia"] = ret_dia
    out["rango_acumulado_ratio"] = rango_acumulado_ratio
    out["es_penultima"] = es_penultima.astype(float)
    out["es_ultima"] = es_ultima.astype(float)
    out["umbral_debilidad"] = umbral_debilidad
    out["umbral_rango"] = umbral_rango
    out["salida_barras"] = salida_barras
    return out


def generate_signals(df, umbral_debilidad, umbral_rango, salida_barras):
    ind = indicators(df, umbral_debilidad, umbral_rango, salida_barras)

    es_penultima = ind["es_penultima"] > 0.5
    condicion_debilidad = ind["ret_dia"] <= -umbral_debilidad
    condicion_volatilidad = ind["rango_acumulado_ratio"] >= umbral_rango

    entries = (es_penultima & condicion_debilidad & condicion_volatilidad).fillna(False)

    # La penúltima barra está, por construcción del calendario de sesión, siempre
    # una barra antes de la última barra del mismo día, y la primera barra del
    # día siguiente llega inmediatamente después (barras consecutivas sin huecos
    # entre sesiones). Por tanto, contar "salida_barras" barras desde la apertura
    # de la sesión siguiente equivale a desplazar la señal de entrada
    # (salida_barras + 1) filas hacia adelante: +1 para llegar al cierre de la
    # última barra del día de entrada, y +salida_barras más para avanzar dentro
    # de la sesión siguiente. Con salida_barras=0 el resultado es el cierre
    # inmediato en la última barra del mismo día. Es un desplazamiento hacia
    # adelante a partir de una señal ya conocida (la entrada), por lo que no
    # introduce información futura.
    desplazamiento = int(salida_barras) + 1
    exits = entries.shift(desplazamiento, fill_value=False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits