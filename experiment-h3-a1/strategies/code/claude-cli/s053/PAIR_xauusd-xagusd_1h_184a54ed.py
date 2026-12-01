import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversion del spread oro-plata sobre desviacion relativa
#
# Construye el spread s = log(close_xauusd) - log(close_xagusd) y su z-score
# sobre una ventana movil. Cuando la plata se queda atras en exceso el spread
# se dispara por encima de su media (z alto) y se espera que revierta: se
# entra corto el spread (vender xauusd / comprar xagusd). Cuando el oro se
# queda atras (z muy negativo) se entra largo el spread (comprar xauusd /
# vender xagusd). La posicion se cierra cuando el z-score revierte hacia
# cero, cuando se dispara aun mas (stop), o al agotar el numero maximo de
# barras en posicion.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # barras para media/desviacion movil del spread
    "umbral_z": (1.0, 3.0, "float"),    # |z| para abrir posicion
    "umbral_salida": (0.0, 1.0, "float"),  # |z| al que se considera "vuelto a la media"
    "z_stop": (2.0, 6.0, "float"),      # |z| extremo que fuerza el cierre (stop)
    "max_barras": (10, 300, "int"),     # barras maximas en posicion antes de cerrar
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, z_stop, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    return pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        },
        index=idx,
    )


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, z_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, z_stop, max_barras)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -umbral_z:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= umbral_z:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -umbral_salida or zi <= -z_stop or barras_en_posicion >= max_barras:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= umbral_salida or zi >= z_stop or barras_en_posicion >= max_barras:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto