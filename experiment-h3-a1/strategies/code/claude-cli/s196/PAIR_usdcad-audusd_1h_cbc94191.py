import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (5, 60, "int"),
    "umbral_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a + log_b

    media = s.rolling(ventana, min_periods=ventana).mean()
    sigma = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / sigma

    desviacion = s - media
    cambio_reciente = s - s.shift(2)

    ratio_reciente = pd.Series(np.nan, index=s.index)
    valido = desviacion.abs() > 1e-12
    ratio_reciente[valido] = cambio_reciente[valido] / desviacion[valido]

    df = pd.DataFrame(
        {
            "log_producto": s,
            "media": media,
            "sigma": sigma,
            "z": z,
            "desviacion": desviacion,
            "cambio_reciente": cambio_reciente,
            "ratio_reciente": ratio_reciente,
        },
        index=s.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max, umbral_stop)
    z = ind["z"]
    cambio = ind["cambio_reciente"]
    ratio = ind["ratio_reciente"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0
    barras_en_trade = 0

    for i in range(n):
        zi = z.iloc[i]
        cambioi = cambio.iloc[i]
        ratioi = ratio.iloc[i]

        if np.isnan(zi) or np.isinf(zi) or np.isnan(ratioi):
            continue

        condicion_dislocacion = ratioi >= 0.5

        if posicion == 0:
            if zi <= -umbral_entrada and cambioi <= 0 and condicion_dislocacion:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_trade = 0
            elif zi >= umbral_entrada and cambioi >= 0 and condicion_dislocacion:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_trade = 0

        elif posicion == 1:
            barras_en_trade += 1
            if abs(zi) <= umbral_salida or abs(zi) >= umbral_stop or barras_en_trade >= barras_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_trade = 0

        elif posicion == -1:
            barras_en_trade += 1
            if abs(zi) <= umbral_salida or abs(zi) >= umbral_stop or barras_en_trade >= barras_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto