import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (4, 40, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def _ultima_barra_sesion(df):
    # Sesión regular US equities ~9:30-16:00 ET con barras horarias
    # ancladas en :30 (9:30,10:30,...,15:30). La última barra de la
    # sesión es la que empieza a las 15:00 (hora local del índice).
    # Esto se determina únicamente con el timestamp de la propia barra
    # (conocimiento de calendario de mercado), sin mirar barras futuras.
    horas = df.index.hour
    return pd.Series(horas == 15, index=df.index)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)
    ultima_barra = _ultima_barra_sesion(df_a)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["ultima_barra_sesion"] = ultima_barra
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["zscore"]
    ultima_barra = ind["ultima_barra_sesion"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    ultima_vals = ultima_barra.values

    for i in range(n):
        zi = z_vals[i]
        es_ultima = bool(ultima_vals[i])

        if np.isnan(zi):
            # Sin dato suficiente, no se puede operar esta barra.
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            # Solo abrir si no es la última barra de la sesión,
            # para garantizar al menos una barra de salida intradía.
            if not es_ultima:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            forzar_cierre = es_ultima or (barras_en_pos >= hold_max)
            reversion = abs(zi) < umbral_salida

            if posicion == 1 and (reversion or forzar_cierre):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (reversion or forzar_cierre):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto