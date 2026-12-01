import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "vol_multiplicador": (0.8, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, vol_multiplicador):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    # Media y desviación sobre ventana de m barras TERMINADA en la barra anterior.
    media_bruta = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desv_bruta = log_spread.rolling(window=ventana, min_periods=ventana).std()
    media = media_bruta.shift(1)
    desv = desv_bruta.shift(1)

    z = (log_spread - media) / desv

    # Filtro de actividad: la desviación típica reciente debe superar su
    # mediana histórica reciente (ventana ampliada, ambas causales).
    vol_mediana = desv.rolling(window=ventana * 3, min_periods=ventana).median()
    umbral_actividad = vol_mediana * vol_multiplicador
    activo = (desv > umbral_actividad).astype(float)

    # Umbral de salida efectivo: nunca puede ser mayor que el de entrada,
    # para evitar que entrada y salida se disparen en la misma barra.
    z_salida_efectivo = min(z_salida, z_entrada * 0.99)

    df = pd.DataFrame(
        {
            "log_spread": log_spread,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_mediana": vol_mediana,
            "umbral_actividad": umbral_actividad,
            "activo": activo,
            "z_salida_efectivo": pd.Series(
                z_salida_efectivo, index=log_spread.index
            ),
        }
    )
    return df


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, vol_multiplicador):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, vol_multiplicador)

    z = ind["z"]
    activo = ind["activo"] > 0.5
    z_salida_efectivo = min(z_salida, z_entrada * 0.99)

    spread_barato = (z < -z_entrada) & activo
    spread_caro = (z > z_entrada) & activo

    condicion_salida = z.abs() < z_salida_efectivo

    entradas_largo = spread_barato.fillna(False)
    entradas_corto = spread_caro.fillna(False)

    salidas_largo = condicion_salida.fillna(False)
    salidas_corto = condicion_salida.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto