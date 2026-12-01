import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (40, 200, "int"),
    "umbral_entrada": (1.0, 2.6, "float"),
    "umbral_salida": (0.1, 0.5, "float"),
    "umbral_stop": (3.0, 5.0, "float"),
    "max_barras": (20, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    """
    df_a = xagusd (plata), df_b = xauusd (oro).
    Construye el log-spread entre plata y oro y su z-score móvil,
    usando únicamente información pasada (rolling, sin center ni shift negativo).
    """
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    # Alinear ambos instrumentos por fecha (por si vinieran con índices
    # ligeramente distintos), sin usar información futura.
    close_a, close_b = close_a.align(close_b, join="inner")

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    desviacion_segura = desviacion.replace(0.0, np.nan)

    z = (spread - media) / desviacion_segura

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    """
    Señales sobre el SPREAD plata/oro (df_a = xagusd, df_b = xauusd):
      - Largo spread: z < -umbral_entrada (plata barata respecto a oro).
      - Corto spread: z > umbral_entrada (plata cara respecto a oro).
      - Salida: |z| <= umbral_salida (reversión completada),
                |z| >= umbral_stop (ruptura estructural, corte de pérdidas),
                o tras max_barras barras de 4h en la posición.
    """
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_valores = z.to_numpy()

    for i in range(n):
        zi = z_valores[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or abs(zi) >= umbral_stop or barras_en_pos >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or abs(zi) >= umbral_stop or barras_en_pos >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto