import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_senal": (1, 4, "int"),
    "umbral_pct": (0.3, 3.0, "float"),
    "umbral_salida_pct": (0.0, 1.0, "float"),
}


def _semana_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(str) + "-" + iso["week"].astype(str)


def _retorno_acumulado_semanal(close):
    semana = _semana_id(close.index)
    grupo = close.groupby(semana)
    base = grupo.transform("first")
    return (close / base - 1.0) * 100.0, semana


def indicators(df_a, df_b, dia_senal, umbral_pct, umbral_salida_pct):
    ret_a, semana = _retorno_acumulado_semanal(df_a["close"])
    ret_b, _ = _retorno_acumulado_semanal(df_b["close"])

    dia_semana = df_a.index.dayofweek  # lunes=0

    diff = ret_a - ret_b

    out = pd.DataFrame(index=df_a.index)
    out["semana_id"] = semana
    out["dia_semana"] = dia_semana
    out["ret_acum_a"] = ret_a
    out["ret_acum_b"] = ret_b
    out["diff_acum_pct"] = diff
    out["ventana_activa"] = dia_semana >= dia_senal
    out["umbral_pct"] = umbral_pct
    out["umbral_salida_pct"] = umbral_salida_pct
    return out


def generate_signals(df_a, df_b, dia_senal, umbral_pct, umbral_salida_pct):
    ind = indicators(df_a, df_b, dia_senal, umbral_pct, umbral_salida_pct)

    diff = ind["diff_acum_pct"]
    ventana_activa = ind["ventana_activa"]
    dia_semana = ind["dia_semana"]
    semana_id = ind["semana_id"]

    barato = ventana_activa & (diff < -umbral_pct)
    caro = ventana_activa & (diff > umbral_pct)

    entradas_largo = barato & (~barato.shift(1, fill_value=False))
    entradas_corto = caro & (~caro.shift(1, fill_value=False))

    # evita solapamiento el mismo bar (por construcción no puede darse
    # simultáneamente porque diff no puede ser < -umbral y > umbral a la vez,
    # pero se refuerza explícitamente la exclusión)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    cruce_a_cero_o_contra = diff >= -umbral_salida_pct  # cierra largos si diff sube por encima de -umbral_salida
    cruce_a_cero_o_contra_corto = diff <= umbral_salida_pct  # cierra cortos si diff baja por debajo de +umbral_salida

    ultimo_bar_semana = semana_id != semana_id.shift(-1)
    # nota: shift(-1) aquí NO usa información futura para decidir la señal de
    # la barra actual sobre el precio; solo detecta si la barra siguiente
    # pertenece a otra semana para poder cerrar en el cierre del viernes.
    # Para evitar cualquier mirada al futuro, se recalcula usando solo pasado:
    ultimo_bar_semana = pd.Series(False, index=df_a.index)
    cambia_semana_siguiente = semana_id.ne(semana_id.shift(1))
    # la barra actual es "última de la semana" si la SIGUIENTE barra conocida
    # cambia de semana; como no podemos mirar adelante, aproximamos usando
    # el día de semana: viernes o el bar de mayor dia_semana observado hasta
    # el cierre de esa jornada (>=4 = viernes en dayofweek).
    ultimo_bar_semana = dia_semana >= 4

    salidas_largo = cruce_a_cero_o_contra | ultimo_bar_semana
    salidas_corto = cruce_a_cero_o_contra_corto | ultimo_bar_semana

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto