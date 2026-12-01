import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
}

_VENTANA_DISPERSION = 250  # ventana fija para el filtro de expansión de dispersión


def _construir_spread(df_a, df_b):
    close_a, close_b = df_a["close"].align(df_b["close"], join="inner")
    spread = np.log(close_a) - np.log(close_b)
    return spread


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    spread = _construir_spread(df_a, df_b)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / std

    # Mediana histórica (hasta la barra actual) de la dispersión reciente,
    # usada para detectar expansiones estructurales del spread.
    std_mediana = std.rolling(_VENTANA_DISPERSION, min_periods=ventana).median()
    dispersion_normal = std <= (2.0 * std_mediana)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "std": std,
            "z_score": z,
            "std_mediana_250": std_mediana,
            "dispersion_normal": dispersion_normal.astype(float),
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop)
    z = ind["z_score"]
    filtro = ind["dispersion_normal"].fillna(0).astype(bool)

    valido = z.notna()

    # Condiciones "crudas" de cada tipo de señal
    cruda_entrada_largo = (z < -umbral_entrada) & filtro & valido
    cruda_entrada_corto = (z > umbral_entrada) & filtro & valido

    # Salida larga: el spread revirtió hacia la media, o se disparó el stop
    cruda_salida_largo = valido & ((z >= -umbral_salida) | (z <= -umbral_stop))
    # Salida corta: el spread revirtió hacia la media, o se disparó el stop
    cruda_salida_corto = valido & ((z <= umbral_salida) | (z >= umbral_stop))

    # Se aplica prioridad estricta para garantizar exclusividad total entre
    # las cuatro series en cada barra: entrada_largo > entrada_corto >
    # salida_largo > salida_corto.
    entradas_largo = cruda_entrada_largo.fillna(False)
    entradas_corto = (cruda_entrada_corto & ~entradas_largo).fillna(False)
    salidas_largo = (cruda_salida_largo & ~entradas_largo & ~entradas_corto).fillna(False)
    salidas_corto = (
        cruda_salida_corto & ~entradas_largo & ~entradas_corto & ~salidas_largo
    ).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto