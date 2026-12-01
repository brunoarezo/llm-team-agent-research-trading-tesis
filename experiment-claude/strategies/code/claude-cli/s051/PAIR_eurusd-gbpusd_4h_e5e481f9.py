import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 240, "int"),
    "umbral_entrada": (1.0, 2.5, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "umbral_dislocacion": (3.0, 5.0, "float"),
    "barras_max": (30, 120, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    spread = (ret_a - ret_b).cumsum()
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0, np.nan)
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_dislocacion, barras_max):
    spread, media, desv, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_movil"] = media
    out["desviacion"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_dislocacion, barras_max):
    spread, media, desv, z = _zscore(df_a, df_b, ventana)

    z_valido = z.notna()
    z_prev = z.shift(1)
    z_prev_valido = z_prev.notna()

    entradas_largo = z_valido & (z < -umbral_entrada) & (z.abs() <= umbral_dislocacion)
    entradas_corto = z_valido & (z > umbral_entrada) & (z.abs() <= umbral_dislocacion)

    # Salidas por reversión a la media
    salida_media_largo = z_valido & (z.abs() < umbral_salida)
    salida_media_corto = salida_media_largo.copy()

    # Salida por dislocación estructural (ruptura del vínculo)
    salida_dislocacion = z_valido & (z.abs() > umbral_dislocacion)

    # Salida por tiempo: se rastrea cuántas barras lleva abierta una posición
    # usando un contador basado en el cruce de umbrales de entrada/salida,
    # sin mirar al futuro en ningún momento.
    n = len(df_a.index)
    barras_en_largo = np.zeros(n, dtype=np.int64)
    barras_en_corto = np.zeros(n, dtype=np.int64)

    entradas_largo_np = entradas_largo.to_numpy()
    entradas_corto_np = entradas_corto.to_numpy()
    salida_media_np = salida_media_largo.to_numpy()
    salida_disloc_np = salida_dislocacion.to_numpy()

    en_largo = False
    en_corto = False
    cont_largo = 0
    cont_corto = 0
    salida_tiempo_largo = np.zeros(n, dtype=bool)
    salida_tiempo_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        # Actualiza estado de posición larga del spread
        if en_largo:
            cont_largo += 1
            if salida_media_np[i] or salida_disloc_np[i]:
                en_largo = False
                cont_largo = 0
            elif cont_largo >= barras_max:
                salida_tiempo_largo[i] = True
                en_largo = False
                cont_largo = 0
        if not en_largo and entradas_largo_np[i] and not en_corto:
            en_largo = True
            cont_largo = 0

        # Actualiza estado de posición corta del spread
        if en_corto:
            cont_corto += 1
            if salida_media_np[i] or salida_disloc_np[i]:
                en_corto = False
                cont_corto = 0
            elif cont_corto >= barras_max:
                salida_tiempo_corto[i] = True
                en_corto = False
                cont_corto = 0
        if not en_corto and entradas_corto_np[i] and not en_largo:
            en_corto = True
            cont_corto = 0

    salidas_largo = salida_media_largo | salida_dislocacion | pd.Series(salida_tiempo_largo, index=df_a.index)
    salidas_corto = salida_media_corto | salida_dislocacion | pd.Series(salida_tiempo_corto, index=df_a.index)

    # Garantiza exclusividad estricta entrada larga / entrada corta
    entradas_largo = entradas_largo & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto