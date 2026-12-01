import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Reversion del spread EURJPY-AUDJPY (pair_mean_reversion)
#
# Ambos cruces comparten la pata corta en yen. En horario asiatico el AUDJPY
# concentra la liquidacion forzosa del carry trade mientras el EURJPY apenas
# cotiza, lo que abre dislocaciones del spread log(eurjpy)-log(audjpy) que no
# reflejan diferencia economica real. Al abrir Londres el spread se recompone.
# Por eso solo se buscan entradas durante la sesion asiatica / primera hora de
# Londres (franja horaria fija, no optimizable: es la premisa estructural de
# la idea, no un parametro de ajuste).
# ---------------------------------------------------------------------------

# Ventana horaria (UTC) donde vive la dislocacion: sesion asiatica completa
# mas la primera hora de Londres. Es una regla estructural fija, no un
# hiperparametro.
HORA_INICIO_SESION = 0
HORA_FIN_SESION = 9

# Proxy de "cierre de viernes" en barras de 30min (UTC) para evitar el hueco
# de fin de semana.
HORA_CIERRE_VIERNES = 20

PARAM_SPACE = {
    "ventana": (80, 320, "int"),          # ventana del z-score, centrada ~200
    "umbral_entrada": (1.0, 2.2, "float"),  # |z| minimo para abrir spread
    "umbral_salida": (0.05, 0.45, "float"), # |z| maximo para cerrar spread
    "max_barras": (20, 140, "int"),         # limite de barras en posicion
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    """
    df_a = eurjpy, df_b = audjpy.
    Devuelve el spread log y sus estadisticos moviles, todos calculados solo
    con informacion hasta la barra actual (rolling trailing, sin center).
    """
    ventana = int(ventana)

    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    desviacion_segura = desviacion.replace(0.0, np.nan)

    zscore = (spread - media) / desviacion_segura

    hora = pd.Series(spread.index.hour, index=spread.index)
    dia_semana = pd.Series(spread.index.dayofweek, index=spread.index)

    en_sesion = (hora >= HORA_INICIO_SESION) & (hora < HORA_FIN_SESION)
    cierre_viernes = (dia_semana == 4) & (hora >= HORA_CIERRE_VIERNES)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "en_sesion": en_sesion,
            "cierre_viernes": cierre_viernes,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)
    z = ind["zscore"]
    en_sesion = ind["en_sesion"]
    cierre_viernes = ind["cierre_viernes"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    max_barras_int = int(max_barras)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    en_sesion_vals = en_sesion.to_numpy()
    cierre_vals = cierre_viernes.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if posicion == 1:
            barras_en_posicion += 1
            salir = (
                abs(zi) < umbral_salida
                or barras_en_posicion >= max_barras_int
                or cierre_vals[i]
            )
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            salir = (
                abs(zi) < umbral_salida
                or barras_en_posicion >= max_barras_int
                or cierre_vals[i]
            )
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        else:
            if en_sesion_vals[i]:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto