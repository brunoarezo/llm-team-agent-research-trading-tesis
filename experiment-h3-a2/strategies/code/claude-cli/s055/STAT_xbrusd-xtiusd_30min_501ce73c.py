import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 100, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.2, 1.2, "float"),
    "umbral_movimiento": (0.8, 2.5, "float"),
    "umbral_stop": (3.0, 5.5, "float"),
}


def _construir_spread(df_a, df_b):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    spread = np.log(close_a.loc[idx]) - np.log(close_b.loc[idx])
    return spread.reindex(idx)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_movimiento, umbral_stop):
    spread = _construir_spread(df_a, df_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z_score = (spread - media) / desviacion

    desplazamiento_4b = (spread - spread.shift(4)).abs()
    desplazamiento_normalizado = desplazamiento_4b / desviacion

    hora_utc = pd.Series(spread.index.hour, index=spread.index)
    ventana_baja_liquidez = (hora_utc >= 0) & (hora_utc < 7)

    hora_del_dia = spread.index.hour + spread.index.minute / 60.0
    fin_sesion_americana = hora_del_dia >= 21.0

    df_ind = pd.DataFrame({
        "spread": spread,
        "media": media,
        "desviacion": desviacion,
        "z_score": z_score,
        "desplazamiento_4b": desplazamiento_4b,
        "desplazamiento_normalizado": desplazamiento_normalizado,
        "ventana_baja_liquidez": ventana_baja_liquidez,
        "fin_sesion_americana": fin_sesion_americana,
    }, index=spread.index)

    return df_ind


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_movimiento, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_movimiento, umbral_stop)

    z = ind["z_score"]
    idx = ind.index

    datos_validos = z.notna() & ind["desviacion"].notna() & (ind["desviacion"] > 0)

    condicion_movimiento_brusco = ind["desplazamiento_normalizado"] >= umbral_movimiento
    condicion_horario = ind["ventana_baja_liquidez"]

    condicion_entrada_base = datos_validos & condicion_horario & condicion_movimiento_brusco

    # Spread barato -> largo el spread (comprar A, vender B)
    entradas_largo = condicion_entrada_base & (z < -umbral_entrada)

    # Spread caro -> corto el spread (vender A, comprar B)
    entradas_corto = condicion_entrada_base & (z > umbral_entrada)

    # Salidas: reversión hacia la media o fin de sesión americana o stop loss
    salida_por_reversión = z.abs() <= umbral_salida
    salida_por_stop = z.abs() >= umbral_stop
    salida_por_horario = ind["fin_sesion_americana"]

    condicion_salida = datos_validos & (salida_por_reversión | salida_por_stop | salida_por_horario)
    condicion_salida = condicion_salida | (~datos_validos)

    salidas_largo = condicion_salida.copy()
    salidas_corto = condicion_salida.copy()

    # Garantizar exclusividad entre entradas largo/corto
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    entradas_largo = entradas_largo.reindex(idx, fill_value=False)
    salidas_largo = salidas_largo.reindex(idx, fill_value=False)
    entradas_corto = entradas_corto.reindex(idx, fill_value=False)
    salidas_corto = salidas_corto.reindex(idx, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto