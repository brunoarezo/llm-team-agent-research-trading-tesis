import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_salida": (2.5, 5.0, "float"),
    "ventana_amplitud": (100, 1000, "int"),
}


def _calcular_zscore(df_a, df_b, ventana, ventana_amplitud):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion

    mediana_desviacion = desviacion.rolling(
        window=ventana_amplitud, min_periods=ventana_amplitud
    ).median()

    amplitud_suficiente = desviacion > mediana_desviacion

    return spread, media, desviacion, zscore, mediana_desviacion, amplitud_suficiente


def indicators(df_a, df_b, ventana, umbral_z, umbral_z_salida, ventana_amplitud):
    spread, media, desviacion, zscore, mediana_desviacion, amplitud_suficiente = _calcular_zscore(
        df_a, df_b, ventana, ventana_amplitud
    )

    resultado = pd.DataFrame(index=df_a.index)
    resultado["spread"] = spread
    resultado["media_spread"] = media
    resultado["desviacion_spread"] = desviacion
    resultado["zscore"] = zscore
    resultado["mediana_desviacion"] = mediana_desviacion
    resultado["amplitud_suficiente"] = amplitud_suficiente

    return resultado


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_z_salida, ventana_amplitud):
    spread, media, desviacion, zscore, mediana_desviacion, amplitud_suficiente = _calcular_zscore(
        df_a, df_b, ventana, ventana_amplitud
    )

    zscore_valido = zscore.notna() & amplitud_suficiente

    zscore_prev = zscore.shift(1)
    valido_prev = zscore_valido.shift(1).fillna(False).astype(bool)

    # Entrada largo del spread: dislocación barata con amplitud suficiente
    entradas_largo = zscore_valido & (zscore < -umbral_z)

    # Entrada corto del spread: dislocación cara con amplitud suficiente
    entradas_corto = zscore_valido & (zscore > umbral_z)

    # Aseguramos exclusión mutua explícita (por construcción ya lo son,
    # dado que -umbral_z < umbral_z, pero se refuerza por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    # Salida largo: el z-score cruza cero hacia arriba (convergencia)
    # o rompe el régimen superando umbral_z_salida en contra (hacia arriba)
    cruce_cero_al_alza = valido_prev & (zscore_prev < 0) & (zscore >= 0)
    ruptura_regimen_largo = zscore_valido & (zscore > umbral_z_salida)
    salidas_largo = cruce_cero_al_alza | ruptura_regimen_largo

    # Salida corto: el z-score cruza cero hacia abajo (convergencia)
    # o rompe el régimen superando -umbral_z_salida en contra (hacia abajo)
    cruce_cero_a_la_baja = valido_prev & (zscore_prev > 0) & (zscore <= 0)
    ruptura_regimen_corto = zscore_valido & (zscore < -umbral_z_salida)
    salidas_corto = cruce_cero_a_la_baja | ruptura_regimen_corto

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto