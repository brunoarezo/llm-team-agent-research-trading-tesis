import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "n_impulso": (2, 12, "int"),
    "impulso_min": (0.2, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, n_impulso, impulso_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    impulso = z - z.shift(n_impulso)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "impulso": impulso,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, n_impulso, impulso_min):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, n_impulso, impulso_min)
    z = ind["z"]
    impulso = ind["impulso"]

    valid = z.notna() & impulso.notna()

    z_stop = z_entrada  # amplitud adicional más allá de z_entrada antes de invalidar

    # dislocación barata (z muy negativo) causada por caída brusca del spread
    cond_largo_dislocacion = valid & (z < -z_entrada) & (impulso < -impulso_min)
    # dislocación cara (z muy positivo) causada por subida brusca del spread
    cond_corto_dislocacion = valid & (z > z_entrada) & (impulso > impulso_min)

    entradas_largo = cond_largo_dislocacion & (~cond_corto_dislocacion)
    entradas_corto = cond_corto_dislocacion & (~cond_largo_dislocacion)

    # salidas por convergencia: |z| vuelve a cruzar z_salida hacia cero
    salidas_largo = valid & (z >= -z_salida)
    salidas_corto = valid & (z <= z_salida)

    # salida forzada de protección: la dislocación se ensancha demasiado
    stop_largo = valid & (z < -(z_entrada + z_stop))
    stop_corto = valid & (z > (z_entrada + z_stop))

    salidas_largo = salidas_largo | stop_largo
    salidas_corto = salidas_corto | stop_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto