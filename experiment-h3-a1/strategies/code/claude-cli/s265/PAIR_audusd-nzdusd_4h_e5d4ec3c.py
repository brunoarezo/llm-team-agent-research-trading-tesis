import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_ancla": (40, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.2, "float"),
    "hold_max": (10, 150, "int"),
    "ventana_compresion": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana_ancla, umbral_z, z_salida, hold_max, ventana_compresion):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    # Log-spread sobre barras cerradas (causal, sin reindex hacia adelante)
    spread = np.log(close_a) - np.log(close_b)
    spread = spread.reindex(df_a.index)

    media_ancla = spread.rolling(window=ventana_ancla, min_periods=ventana_ancla).mean()
    desviacion_ancla = spread.rolling(window=ventana_ancla, min_periods=ventana_ancla).std()
    desviacion_ancla_segura = desviacion_ancla.where(desviacion_ancla > 1e-12)

    z = (spread - media_ancla) / desviacion_ancla_segura

    # Filtro de compresión: dispersión reciente vs. su propia mediana histórica (ambas causales)
    std_corto = spread.rolling(window=ventana_compresion, min_periods=ventana_compresion).std()
    mediana_std_corto = std_corto.rolling(window=ventana_ancla, min_periods=ventana_ancla).median()
    compresion = (std_corto < mediana_std_corto).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_ancla": media_ancla,
            "desviacion_ancla": desviacion_ancla,
            "z": z,
            "std_corto": std_corto,
            "mediana_std_corto": mediana_std_corto,
            "compresion": compresion,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_ancla, umbral_z, z_salida, hold_max, ventana_compresion):
    ind = indicators(df_a, df_b, ventana_ancla, umbral_z, z_salida, hold_max, ventana_compresion)

    idx = df_a.index
    n = len(idx)

    # Copias propias, siempre escribibles (nunca se reutilizan arrays del input)
    z = ind["z"].to_numpy(dtype=float, copy=True)
    compresion = ind["compresion"].to_numpy(dtype=float, copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    stop_estructural = umbral_z + 1.5

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            comp_ok = compresion[i] > 0.5
            if comp_ok and zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barra_entrada = i
            elif comp_ok and zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barra_entrada = i
        else:
            barras_en_posicion = i - barra_entrada
            reversion = abs(zi) < z_salida
            tiempo_agotado = barras_en_posicion >= hold_max
            ruptura = abs(zi) > stop_estructural

            if reversion or tiempo_agotado or ruptura:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barra_entrada = -1

    entradas_largo_s = pd.Series(entradas_largo, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s