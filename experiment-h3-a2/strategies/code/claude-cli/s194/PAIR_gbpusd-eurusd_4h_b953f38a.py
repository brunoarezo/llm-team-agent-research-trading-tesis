import numpy as np
import pandas as pd

# ============================================================================
# Estrategia: Reversion del spread gbpusd-eurusd por z-score del log-cociente
# Tipo: pairs_mean_reversion
# Instrumentos: A = gbpusd, B = eurusd   (Timeframe recomendado: 4h)
#
# s = log(gbpusd) - log(eurusd)   (equivalente al log de eurgbp invertido)
# z = (s - media_movil(s)) / desviacion_movil(s)
#
# "Largo el spread" (comprar gbpusd, vender eurusd) cuando z < -umbral_z (spread
# barato). "Corto el spread" (vender gbpusd, comprar eurusd) cuando z > +umbral_z
# (spread caro). Se cierra cuando |z| revierte por debajo de umbral_salida_z,
# o por tiempo tras hold_max barras si la reversion no llega.
# ============================================================================

PARAM_SPACE = {
    "ventana": (20, 200, "int"),          # barras de 4h para media/desv. del spread (~centrado en 10-15 dias)
    "umbral_z_entrada": (1.0, 3.0, "float"),   # banda de entrada, centrada en 2 sigma
    "umbral_z_salida": (0.0, 1.0, "float"),    # banda de salida hacia la media
    "hold_max": (10, 60, "int"),          # barras maximas en posicion antes de salir por tiempo
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    """
    Calcula el spread continuo y su z-score entre gbpusd (df_a) y eurusd (df_b).

    Devuelve un DataFrame indexado como df_a con:
      - spread:   log(close_a) - log(close_b)
      - media:    media movil del spread sobre 'ventana' barras (solo pasado)
      - desviacion: desviacion estandar movil del spread sobre 'ventana' barras
      - zscore:   (spread - media) / desviacion
    """
    idx = df_a.index
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    desviacion_segura = desviacion.replace(0.0, np.nan)
    zscore = (spread - media) / desviacion_segura

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    """
    Genera las cuatro series booleanas de la estrategia de pares.

    Largo del spread  -> comprar gbpusd (A), vender eurusd (B)
    Corto del spread   -> vender gbpusd (A), comprar eurusd (B)

    Reglas:
      - Entrar largo spread cuando z < -umbral_z_entrada (spread anormalmente barato)
      - Entrar corto spread cuando z > +umbral_z_entrada (spread anormalmente caro)
      - Salir de la posicion abierta cuando |z| < umbral_z_salida (reversion a la media)
        o cuando han pasado hold_max barras desde la entrada sin haber revertido.
    """
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max)
    idx = ind.index
    z = ind["zscore"]

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    estado = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zt = z_vals[i]
        if np.isnan(zt):
            continue

        if estado == 0:
            if zt < -umbral_z_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif zt > umbral_z_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            if abs(zt) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if abs(zt) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto