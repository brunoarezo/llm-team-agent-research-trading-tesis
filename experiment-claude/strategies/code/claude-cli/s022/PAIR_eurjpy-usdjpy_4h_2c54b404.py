import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana, umbral_entrada, umbral_salida):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desviacion
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_movil": media,
            "desviacion_tipica": desviacion,
            "z": z,
            "banda_entrada_superior": pd.Series(umbral_entrada, index=idx),
            "banda_entrada_inferior": pd.Series(-umbral_entrada, index=idx),
            "banda_salida": pd.Series(umbral_salida, index=idx),
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # hold_max no genera una columna continua propia (es un contador de barras,
    # no un estadístico del spread); se declara para mantener la firma alineada
    # con PARAM_SPACE.
    return _spread_zscore(df_a, df_b, ventana, umbral_entrada, umbral_salida)


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = _spread_zscore(df_a, df_b, ventana, umbral_entrada, umbral_salida)
    idx = ind.index
    n = len(idx)

    # Copia propia y escribible: nunca se toca el buffer interno de pandas/numpy.
    z_vals = np.asarray(ind["z"].to_numpy(), dtype=float).copy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0
    z_prev = np.nan

    for i in range(n):
        z_i = z_vals[i]
        posicion_al_inicio = posicion

        cruzo_abajo = (
            not np.isnan(z_i)
            and not np.isnan(z_prev)
            and z_i < -umbral_entrada
            and z_prev >= -umbral_entrada
        )
        cruzo_arriba = (
            not np.isnan(z_i)
            and not np.isnan(z_prev)
            and z_i > umbral_entrada
            and z_prev <= umbral_entrada
        )

        # --- Gestión de salida de la posición abierta (si la hay) ---
        if posicion == 1:
            barras_en_posicion += 1
            salida_por_banda = (not np.isnan(z_i)) and (abs(z_i) < umbral_salida)
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_banda or salida_por_tiempo:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salida_por_banda = (not np.isnan(z_i)) and (abs(z_i) < umbral_salida)
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_banda or salida_por_tiempo:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        # --- Gestión de entrada: solo si YA estábamos planos al abrir la barra,
        # así una salida y una entrada nunca comparten la misma barra. ---
        if posicion_al_inicio == 0 and posicion == 0:
            if cruzo_abajo:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruzo_arriba:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

        z_prev = z_i

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto