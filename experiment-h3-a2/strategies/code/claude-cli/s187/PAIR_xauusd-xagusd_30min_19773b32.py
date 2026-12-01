import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_std": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "min_barras_dia": (2, 10, "int"),
    "hora_cierre": (14, 23, "int"),
}


def indicators(df_a, df_b, ventana_std, umbral_z, min_barras_dia, hora_cierre):
    """
    df_a = xauusd, df_b = xagusd (barras 30min, mismo index).

    Devuelve:
      r          : log(close_a) - log(close_b)
      barra_dia  : nº de barra cerrada dentro del día en curso (1,2,3,...)
      m          : media de r sobre las barras YA CERRADAS del día en curso
                   (media expansiva ancorada a las 00:00 de cada día, solo
                   pasado + barra actual, nunca futuro)
      s          : desviación típica de r sobre las últimas ventana_std
                   barras cerradas (rolling causal)
      z          : (r - m) / s, solo definido si hay al menos
                   min_barras_dia barras cerradas hoy y s > 0
      fin_sesion : True si la hora de la barra ya alcanzó hora_cierre
                   (usa solo el timestamp propio de la barra actual)
    """
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    r = np.log(close_a) - np.log(close_b)
    idx = r.index

    # Clave de día: solo usa la fecha calendario de la propia barra (info conocida)
    dia = idx.normalize()

    grupo_dia = r.groupby(dia)

    # nº de barra cerrada dentro del día (causal, cumcount solo mira hacia atrás)
    barra_dia = grupo_dia.cumcount() + 1

    # media expansiva intradía: para cada barra, media de r desde el inicio
    # del día hasta esa barra inclusive (nunca usa barras futuras ni de otros días)
    m = grupo_dia.expanding().mean()
    m = m.droplevel(0)
    m = m.reindex(idx)

    # desviación típica sobre las últimas ventana_std barras cerradas (rolling causal)
    s = r.rolling(window=ventana_std, min_periods=ventana_std).std()

    valido = (barra_dia >= min_barras_dia) & s.gt(0)
    z = (r - m) / s
    z = z.where(valido)

    fin_sesion = pd.Series(idx.hour, index=idx) >= hora_cierre

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["barra_dia"] = barra_dia
    out["m"] = m
    out["s"] = s
    out["z"] = z
    out["fin_sesion"] = fin_sesion
    return out


def generate_signals(df_a, df_b, ventana_std, umbral_z, min_barras_dia, hora_cierre):
    ind = indicators(df_a, df_b, ventana_std, umbral_z, min_barras_dia, hora_cierre)

    idx = df_a.index
    r = ind["r"]
    m = ind["m"]
    z = ind["z"]
    fin_sesion = ind["fin_sesion"]

    dif = r - m  # distancia de r a su media intradía

    # Spread barato -> largo el spread (comprar A / xauusd, vender B / xagusd)
    barato = z < -umbral_z
    # Spread caro -> corto el spread (vender A / xauusd, comprar B / xagusd)
    caro = z > umbral_z

    # No abrir posiciones nuevas en el tramo final de la sesión: se cerrarian
    # en la misma barra, lo que rompería la exclusividad entrada/salida.
    entradas_largo = (barato & ~fin_sesion).fillna(False)
    entradas_corto = (caro & ~fin_sesion).fillna(False)

    # Cruce de r sobre su propia media intradía (usa solo pasado: shift(1) es rezago, no futuro)
    dif_prev = dif.shift(1)
    cruce_al_alza = (dif >= 0) & (dif_prev < 0)
    cruce_a_la_baja = (dif <= 0) & (dif_prev > 0)

    salidas_largo = (cruce_al_alza | fin_sesion).fillna(False)
    salidas_corto = (cruce_a_la_baja | fin_sesion).fillna(False)

    entradas_largo = entradas_largo.reindex(idx, fill_value=False)
    salidas_largo = salidas_largo.reindex(idx, fill_value=False)
    entradas_corto = entradas_corto.reindex(idx, fill_value=False)
    salidas_corto = salidas_corto.reindex(idx, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto