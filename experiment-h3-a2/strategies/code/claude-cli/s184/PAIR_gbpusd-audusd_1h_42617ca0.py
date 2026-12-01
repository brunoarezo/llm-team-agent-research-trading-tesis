import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    """
    df_a = gbpusd, df_b = audusd.
    Expone el log-cociente de cierres, su media móvil, su desviación
    estándar y el z-score resultante. Todo calculado con rolling
    estándar (ventana hacia atrás), sin usar información futura.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media_movil = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv_std = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z_score = (log_ratio - media_movil) / desv_std

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media_movil": media_movil,
            "desv_std": desv_std,
            "z_score": z_score,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    """
    Largo del spread (largo gbpusd / corto audusd) cuando z < -umbral_z.
    Corto del spread (corto gbpusd / largo audusd) cuando z > +umbral_z.
    Salida cuando |z| < umbral_salida (cruce de la media) o al alcanzar
    hold_max barras desde la entrada, lo que ocurra primero.

    Se implementa como máquina de estados barra a barra para garantizar
    que, en todo momento, solo hay una posición abierta (o ninguna) y
    que las cuatro señales son mutuamente excluyentes.
    """
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z_score"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto