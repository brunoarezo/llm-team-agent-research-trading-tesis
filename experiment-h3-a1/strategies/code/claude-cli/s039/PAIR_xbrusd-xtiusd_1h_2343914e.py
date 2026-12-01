import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 250, "int"),        # ventana de la media/desv movil del spread (referencia: 120)
    "umbral_entrada": (1.2, 3.0, "float"),  # z-score que abre posicion (referencia: 2.0)
    "umbral_salida": (0.1, 1.0, "float"),   # z-score que cierra por reversion a la media (referencia: 0.3)
    "umbral_stop": (2.5, 5.0, "float"),     # z-score que cierra por stop en contra (referencia: 3.5)
    "max_barras": (20, 120, "int"),         # barras maximas en posicion antes de cierre forzado (referencia: 60)
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    """
    Calcula el log-spread entre A (xbrusd) y B (xtiusd) y su z-score movil.
    Todos los estadisticos usan solo informacion hasta la barra actual
    (rolling con min_periods=ventana, sin center ni shift negativo).
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    """
    Largo del spread = comprar A (xbrusd) y vender B (xtiusd).
    Corto del spread = vender A (xbrusd) y comprar B (xtiusd).

    Entrada larga: z < -umbral_entrada (spread barato).
    Entrada corta: z > +umbral_entrada (spread caro).
    Salida (cualquiera): |z| < umbral_salida (reversion a la media),
                          o z se va aun mas en contra superando umbral_stop,
                          o se cumplen max_barras en la posicion.
    """
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras)
    z = ind["zscore"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z.iloc[i]
        if pd.isna(zi) or not np.isfinite(zi):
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
            if abs(zi) < umbral_salida or zi < -umbral_stop or barras_en_pos >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or zi > umbral_stop or barras_en_pos >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto