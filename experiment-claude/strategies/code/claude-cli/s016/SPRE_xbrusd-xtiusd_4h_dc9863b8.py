import numpy as np
import pandas as pd

# Estrategia de PAR: reversión del spread Brent-WTI (log-precio) tras una
# dislocación mecánica rápida (ventana de rolo de índices de materias primas).
#
# df_a -> xbrusd (Brent), df_b -> xtiusd (WTI)

PARAM_SPACE = {
    "ventana": (100, 400, "int"),        # ventana de mediana/MAD del spread (centrado ~250 barras 4h)
    "umbral_z": (1.0, 3.0, "float"),     # múltiplo de MAD para considerar el spread barato/caro
    "ventana_impulso": (2, 8, "int"),    # nº de barras para medir la velocidad de la dislocación (centrado ~3-4)
    "barras_salida": (10, 60, "int"),    # nº máx. de barras en posición (centrado ~30, ~5 días en 4h)
    "mult_stop": (1.5, 4.0, "float"),    # múltiplo adicional de umbral_z*MAD para el stop estructural
}


def _spread_stats(df_a, df_b, ventana):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    mediana = s.rolling(ventana, min_periods=ventana).median()
    desviacion = s - mediana
    mad = desviacion.abs().rolling(ventana, min_periods=ventana).median()
    return s, mediana, desviacion, mad


def indicators(df_a, df_b, ventana, umbral_z, ventana_impulso, barras_salida, mult_stop):
    s, mediana, desviacion, mad = _spread_stats(df_a, df_b, ventana)

    cambio_impulso = s - s.shift(ventana_impulso)

    # fracción (con signo) de la desviación total explicada por el cambio reciente;
    # 0 cuando la desviación es (casi) nula, para evitar divisiones inestables.
    desviacion_segura = desviacion.where(desviacion.abs() > 1e-12, np.nan)
    ratio_impulso = (cambio_impulso / desviacion_segura).fillna(0.0)

    umbral_entrada = umbral_z * mad
    umbral_stop = mult_stop * umbral_z * mad

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mediana"] = mediana
    out["mad"] = mad
    out["desviacion"] = desviacion
    out["cambio_impulso"] = cambio_impulso
    out["ratio_impulso"] = ratio_impulso
    out["umbral_entrada"] = umbral_entrada
    out["umbral_stop"] = umbral_stop
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_impulso, barras_salida, mult_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z, ventana_impulso, barras_salida, mult_stop)

    desviacion = ind["desviacion"]
    mad = ind["mad"]
    ratio_impulso = ind["ratio_impulso"]
    umbral_entrada = ind["umbral_entrada"]
    umbral_stop = ind["umbral_stop"]

    mad_valido = mad > 1e-12
    impulso_rapido = ratio_impulso >= 0.5

    # Spread barato: comprar A (xbrusd), vender B (xtiusd) -> largo del spread.
    # Se exige que la dislocación esté dentro del rango de entrada y todavía no
    # haya cruzado el umbral de stop (si ya lo cruzó, se trata como ruptura
    # estructural, no como oportunidad de reversión mecánica).
    entradas_largo = (
        mad_valido
        & (desviacion < -umbral_entrada)
        & (desviacion > -umbral_stop)
        & impulso_rapido
    ).fillna(False)

    # Spread caro: vender A, comprar B -> corto del spread.
    entradas_corto = (
        mad_valido
        & (desviacion > umbral_entrada)
        & (desviacion < umbral_stop)
        & impulso_rapido
    ).fillna(False)

    # --- Salidas ---
    # 1) reversión: el spread vuelve a cruzar su mediana.
    salida_cruce_largo = (desviacion >= 0).fillna(False)
    salida_cruce_corto = (desviacion <= 0).fillna(False)

    # 2) stop por magnitud: la desviación se amplía más allá del umbral de stop,
    #    señal de cambio estructural en la relación Brent-WTI.
    salida_stop_largo = (desviacion <= -umbral_stop).fillna(False)
    salida_stop_corto = (desviacion >= umbral_stop).fillna(False)

    # 3) salida por tiempo: q barras desde la última entrada (cálculo causal,
    #    solo mira hacia atrás mediante ffill sobre el índice de barra).
    idx = pd.Series(np.arange(len(df_a)), index=df_a.index, dtype="float64")

    ultima_entrada_largo = idx.where(entradas_largo).ffill()
    barras_desde_largo = idx - ultima_entrada_largo
    salida_tiempo_largo = (barras_desde_largo >= barras_salida).fillna(False)

    ultima_entrada_corto = idx.where(entradas_corto).ffill()
    barras_desde_corto = idx - ultima_entrada_corto
    salida_tiempo_corto = (barras_desde_corto >= barras_salida).fillna(False)

    salidas_largo = salida_cruce_largo | salida_stop_largo | salida_tiempo_largo
    salidas_corto = salida_cruce_corto | salida_stop_corto | salida_tiempo_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto