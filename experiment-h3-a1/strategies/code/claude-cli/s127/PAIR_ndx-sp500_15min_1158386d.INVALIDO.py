import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.0, 1.0, "float"),
}


def _retorno_intradia(df):
    dias = df.index.normalize()
    primer_close = df.groupby(dias)["close"].transform("first")
    return df["close"] / primer_close - 1.0, dias


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z):
    r_a, dias_a = _retorno_intradia(df_a)
    r_b, dias_b = _retorno_intradia(df_b)

    d = r_a - r_b
    sigma_d = d.rolling(window=ventana, min_periods=ventana).std()

    z = d / sigma_d

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["sigma_d"] = sigma_d
    out["z"] = z
    out["dia"] = dias_a
    out["es_ultima_barra_sesion"] = dias_a.to_series(index=df_a.index).shift(-1).ne(dias_a).fillna(True) \
        if False else pd.Series(dias_a, index=df_a.index).ne(pd.Series(dias_a, index=df_a.index).shift(-1))
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z)

    d = ind["d"]
    sigma_d = ind["sigma_d"]
    dia = ind["dia"]

    valido = sigma_d.notna() & (sigma_d > 0)

    # última barra de la sesión (para forzar cierre de intradía)
    dia_siguiente = dia.shift(-1)
    ultima_barra_sesion = dia.ne(dia_siguiente)
    ultima_barra_sesion.iloc[-1] = True

    entradas_largo = valido & (d <= -umbral_z * sigma_d)
    entradas_corto = valido & (d >= umbral_z * sigma_d)

    # asegurar exclusividad (por construcción ya lo son, pero se refuerza)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    d_prev = d.shift(1)

    # convergencia: el diferencial cruza 0
    cruce_a_cero_desde_abajo = (d_prev <= -umbral_salida_z * sigma_d.shift(1).fillna(0)) & (d >= -umbral_salida_z * sigma_d)
    cruce_a_cero_desde_arriba = (d_prev >= umbral_salida_z * sigma_d.shift(1).fillna(0)) & (d <= umbral_salida_z * sigma_d)

    salidas_largo = (cruce_a_cero_desde_abajo | ultima_barra_sesion).fillna(False)
    salidas_corto = (cruce_a_cero_desde_arriba | ultima_barra_sesion).fillna(False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto