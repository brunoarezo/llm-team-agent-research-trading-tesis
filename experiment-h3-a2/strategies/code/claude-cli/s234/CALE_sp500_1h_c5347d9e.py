import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 13, "int"),
    "hora_salida": (13, 16, "int"),
    "umbral_ret": (-0.010, 0.002, "float"),
    "dias_activos": (1, 3, "int"),
}


def _dias_incluidos(dias_activos):
    # dias_activos codifica cuantos dias centrales de la semana se incluyen,
    # empezando siempre por martes (1) y sumando miercoles (2) y jueves (3).
    base = [1, 2, 3]
    n = int(round(dias_activos))
    n = max(1, min(3, n))
    return set(base[:n])


def indicators(df, hora_entrada, hora_salida, umbral_ret, dias_activos):
    idx = df.index
    fecha = idx.normalize()

    open_dia = df.groupby(fecha)["open"].transform("first")
    close_dia = df.groupby(fecha)["close"].transform("last")
    ret_dia_actual = (close_dia - open_dia) / open_dia

    # Retorno del dia anterior COMPLETO: se calcula por dia y se desplaza
    # un dia calendario de trading (shift a nivel de dia, sin usar la barra actual).
    ret_por_dia = ret_dia_actual.groupby(fecha).first()
    ret_dia_prev_por_dia = ret_por_dia.shift(1)
    ret_dia_previo = fecha.map(ret_dia_prev_por_dia)
    ret_dia_previo = pd.Series(ret_dia_previo, index=idx)

    out = pd.DataFrame(index=idx)
    out["hora"] = idx.hour
    out["dia_semana"] = idx.dayofweek
    out["ret_dia_previo"] = ret_dia_previo
    out["umbral_ret"] = umbral_ret
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret, dias_activos):
    idx = df.index
    fecha = idx.normalize()
    ind = indicators(df, hora_entrada, hora_salida, umbral_ret, dias_activos)

    dias_ok = _dias_incluidos(dias_activos)
    es_dia_activo = ind["dia_semana"].isin(dias_ok)

    condicion_ret = ind["ret_dia_previo"] < umbral_ret

    entradas = (
        es_dia_activo
        & (ind["hora"] == int(round(hora_entrada)))
        & condicion_ret
        & ind["ret_dia_previo"].notna()
    )

    hora_sal = int(round(hora_salida))
    es_hora_salida = ind["hora"] == hora_sal

    # Ultima barra disponible del dia, usada como salida de respaldo cuando
    # no existe una barra exactamente en hora_salida ese dia.
    pos_en_dia = df.groupby(fecha).cumcount()
    tam_dia = df.groupby(fecha)["close"].transform("size")
    es_ultima_barra_dia = (pos_en_dia + 1) == tam_dia

    existe_hora_salida_en_dia = es_hora_salida.groupby(fecha).transform("any")

    salidas_normales = es_dia_activo & es_hora_salida
    salidas_respaldo = es_dia_activo & es_ultima_barra_dia & (~existe_hora_salida_en_dia)

    salidas = salidas_normales | salidas_respaldo

    entradas = entradas.fillna(False).astype(bool)
    salidas = salidas.fillna(False).astype(bool)

    return entradas, salidas