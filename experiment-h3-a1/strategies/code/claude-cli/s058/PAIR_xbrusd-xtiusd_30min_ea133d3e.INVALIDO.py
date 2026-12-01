import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ancla": (3, 12, "int"),
    "n_dias": (5, 60, "int"),
    "u_entrada": (1.0, 3.0, "float"),
    "u_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _preparar(df_a, df_b, hora_ancla, n_dias, u_entrada, u_salida, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx, "close"]
    b = df_b.loc[idx, "close"]

    r = np.log(a / b)
    dia = pd.Series(idx.normalize(), index=idx)
    hora = idx.hour
    minuto = idx.minute

    # Barra de ancla del día: solo la propia hora de referencia (p.ej. 07:00
    # UTC), regla que depende únicamente del reloj de la barra actual.
    es_ancla_bar = pd.Series((hora == int(hora_ancla)) & (minuto == 0), index=idx)

    # El ancla solo existe DESDE la barra de referencia en adelante: se marca
    # su valor solo en esa barra y se propaga con ffill dentro del propio día
    # (nunca bfill). Las barras previas a la del ancla quedan en NaN: no
    # heredan un valor que en ese instante todavía no existía.
    ancla_puntual = r.where(es_ancla_bar)
    a_d = ancla_puntual.groupby(dia).ffill()
    post_ancla = a_d.notna()

    d = r - a_d

    # Barras transcurridas desde el ancla (0 en la propia barra de ancla),
    # con un cumsum causal calculado día a día.
    barras_desde_ancla = post_ancla.groupby(dia).cumsum() - 1
    barras_desde_ancla = barras_desde_ancla.where(post_ancla)

    # Cierre forzoso de sesión: se fija a una hora de reloj conocida de
    # antemano (última media hora del día calendario). Es una regla sobre el
    # timestamp de la PROPIA barra, no requiere conocer barras futuras ni
    # saber cuál será la última fila observada del día.
    fin_sesion = pd.Series((hora == 23) & (minuto == 30), index=idx)
    forzar_cierre = post_ancla & fin_sesion

    limite_hold = post_ancla & (barras_desde_ancla >= hold_max)

    # Ruido de referencia: media de la desviación típica diaria de d en los
    # n_dias días COMPLETOS anteriores. shift(1) sobre la serie diaria
    # garantiza que el día en curso nunca entra en su propio cálculo de s.
    std_diario = d.groupby(dia).std()
    s_diario = std_diario.rolling(window=n_dias, min_periods=n_dias).mean().shift(1)
    s = dia.map(s_diario)
    s = s.where(s > 1e-12)

    z = d / s

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["a_d"] = a_d
    out["d"] = d
    out["s"] = s
    out["z"] = z
    out["post_ancla"] = post_ancla
    out["forzar_cierre"] = forzar_cierre
    out["limite_hold"] = limite_hold
    return out


def indicators(df_a, df_b, hora_ancla, n_dias, u_entrada, u_salida, hold_max):
    return _preparar(df_a, df_b, hora_ancla, n_dias, u_entrada, u_salida, hold_max)


def generate_signals(df_a, df_b, hora_ancla, n_dias, u_entrada, u_salida, hold_max):
    ind = _preparar(df_a, df_b, hora_ancla, n_dias, u_entrada, u_salida, hold_max)

    z = ind["z"]
    post_ancla = ind["post_ancla"]
    forzar_cierre = ind["forzar_cierre"]
    limite_hold = ind["limite_hold"]

    # u_salida nunca puede solapar la zona de entrada, sea cual sea la
    # combinación de parámetros que pruebe el optimizador.
    u_salida_eff = min(float(u_salida), float(u_entrada) * 0.99)

    puede_entrar = post_ancla & (~forzar_cierre) & z.notna()

    entradas_largo = puede_entrar & (z < -u_entrada)
    entradas_corto = puede_entrar & (z > u_entrada)

    condicion_salida = (z.abs() < u_salida_eff) | forzar_cierre | limite_hold
    condicion_salida = condicion_salida.fillna(False)

    salidas_largo = condicion_salida & (~entradas_largo) & (~entradas_corto)
    salidas_corto = condicion_salida & (~entradas_largo) & (~entradas_corto)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto