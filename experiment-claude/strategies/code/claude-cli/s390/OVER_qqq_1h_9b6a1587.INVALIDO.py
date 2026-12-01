import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_ret": (-0.05, 0.05, "float"),
    "barras_entrada_fin": (1, 4, "int"),
    "salida_barras": (1, 4, "int"),
    "max_barras": (3, 30, "int"),
}


def _sesion_posiciones(df):
    """
    Devuelve, para cada barra, su posicion dentro de la sesion (dia calendario)
    a la que pertenece: posicion desde el inicio del dia (0 = primera barra) y
    posicion desde el final del dia (0 = ultima barra). Tambien devuelve el
    retorno close-a-close del dia calendario anterior, ya materializado antes
    de que empiece el dia actual (no usa ninguna barra del dia actual ni de
    dias futuros).
    """
    dia = pd.Series(df.index.date, index=df.index)
    grp = dia.groupby(dia)

    pos_desde_inicio = grp.cumcount()
    tam_dia = grp.transform("size")
    pos_desde_fin = tam_dia - pos_desde_inicio - 1

    cierre_diario = df["close"].groupby(dia).last()
    retorno_diario = cierre_diario.pct_change()
    # retorno del dia anterior ya cerrado, visible desde el primer instante del dia actual
    retorno_dia_anterior = retorno_diario.shift(1)
    retorno_dia_anterior_mapeado = dia.map(retorno_dia_anterior)

    return dia, pos_desde_inicio, pos_desde_fin, retorno_dia_anterior_mapeado


def indicators(df, umbral_ret, barras_entrada_fin, salida_barras, max_barras):
    dia, pos_desde_inicio, pos_desde_fin, ret_dia_anterior = _sesion_posiciones(df)

    out = pd.DataFrame(index=df.index)
    out["pos_desde_inicio_sesion"] = pos_desde_inicio.astype(float)
    out["pos_desde_fin_sesion"] = pos_desde_fin.astype(float)
    out["retorno_sesion_anterior"] = ret_dia_anterior
    return out


def generate_signals(df, umbral_ret, barras_entrada_fin, salida_barras, max_barras):
    dia, pos_desde_inicio, pos_desde_fin, ret_dia_anterior = _sesion_posiciones(df)

    # Entrada: penultima (o N-esima desde el final, segun barras_entrada_fin)
    # barra de la sesion, solo si el dia calendario anterior (ya cerrado)
    # tuvo un retorno de debilidad confirmada (< umbral_ret).
    entradas = (pos_desde_fin == (barras_entrada_fin - 1)) & (ret_dia_anterior < umbral_ret)
    entradas = entradas.fillna(False)

    # Dias en los que hubo entrada, para saber en que dia siguiente toca salir.
    entrada_por_dia = entradas.groupby(dia).any()
    dia_anterior_tuvo_entrada = entrada_por_dia.shift(1)
    dia_anterior_tuvo_entrada_mapeado = dia.map(dia_anterior_tuvo_entrada).fillna(False).astype(bool)

    # Salida programada: barra salida_barras (contada desde el inicio) de la
    # sesion siguiente a un dia con entrada.
    salida_programada = (pos_desde_inicio == (salida_barras - 1)) & dia_anterior_tuvo_entrada_mapeado

    # Salida forzada de seguridad: si pasan max_barras barras desde la
    # entrada sin haberse cerrado por la via programada.
    n = len(df)
    idx_entrada = pd.Series(
        np.where(entradas.values, np.arange(n), np.nan), index=df.index
    ).ffill()
    barras_desde_entrada = np.arange(n) - idx_entrada.values
    salida_forzada = pd.Series(barras_desde_entrada == max_barras, index=df.index).fillna(False)

    salidas = (salida_programada | salida_forzada).fillna(False)

    entradas = entradas.astype(bool)
    salidas = salidas.astype(bool)

    return entradas, salidas