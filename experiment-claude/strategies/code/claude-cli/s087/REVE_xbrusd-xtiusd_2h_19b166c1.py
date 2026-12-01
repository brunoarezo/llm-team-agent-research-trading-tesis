import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ancla": (100, 600, "int"),
    "n_vol": (10, 60, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, n_ancla, n_vol, z_entrada, z_salida, z_stop):
    # df_a = xbrusd (Brent), df_b = xtiusd (WTI)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b

    # Ancla lenta y robusta (mediana móvil larga) frente a la que se mide
    # la desviación del diferencial. Solo usa datos hasta la barra actual.
    ancla = spread.rolling(window=n_ancla, min_periods=n_ancla).median()

    # Volatilidad rápida del diferencial, también solo pasado.
    vol = spread.rolling(window=n_vol, min_periods=n_vol).std()

    z = (spread - ancla) / vol

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["ancla"] = ancla
    out["vol"] = vol
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ancla, n_vol, z_entrada, z_salida, z_stop):
    ind = indicators(df_a, df_b, n_ancla, n_vol, z_entrada, z_salida, z_stop)
    z = ind["z"]
    valid = z.notna()

    # Entradas: diferencial anormalmente barato -> largo spread (largo Brent,
    # corto WTI). Diferencial anormalmente caro -> corto spread.
    entradas_largo = (z < -z_entrada) & valid
    entradas_corto = (z > z_entrada) & valid

    # Salidas definidas de forma UNIDIRECCIONAL (no con valor absoluto),
    # exactamente para que una barra que salta de una zona de entrada a la
    # contraria dispare la salida de la posición abierta en esa misma barra,
    # junto con (o antes de) la nueva entrada contraria:
    #
    # - Estando largos el spread (entramos con z < -z_entrada), salimos en
    #   cuanto z sube por encima de -z_salida (revirtió lo suficiente). Como
    #   -z_salida es un número pequeño y negativo, cualquier salto de z hacia
    #   territorio positivo (incluida la zona de entrada en corto) también
    #   cumple z > -z_salida, así que la salida se dispara igualmente.
    # - Simétricamente para el corto: salimos en cuanto z baja por debajo de
    #   z_salida, lo que también cubre un salto directo hacia la zona de
    #   entrada en largo.
    # - Además, un stop de ruptura estructural: si z se aleja aún más allá de
    #   z_stop en la misma dirección de la posición, se corta.
    salidas_largo = ((z > -z_salida) | (z < -z_stop)) & valid
    salidas_corto = ((z < z_salida) | (z > z_stop)) & valid

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto