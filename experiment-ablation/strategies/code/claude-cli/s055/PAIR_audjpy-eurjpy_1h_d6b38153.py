import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Reversion del spread AUDJPY-EURJPY intradia
#
# Ambos cruces comparten la misma pata JPY, por lo que su log-spread aisla la
# diferencia de fuerza AUD-EUR. Fuera de Tokio/Londres el flujo de cobertura
# de yenes se reparte de forma desigual entre los dos cruces y el desfase se
# corrige en pocas horas: eso es lo que se explota operando el spread en
# reversion a la media, con salida forzada por tiempo para cortar la cola de
# rupturas estructurales.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),          # ventana de media/desviacion del spread
    "umbral_z": (1.0, 3.0, "float"),      # z-score de entrada
    "umbral_salida": (0.1, 0.8, "float"), # z-score de salida por reversion
    "barras_max": (10, 150, "int"),       # salida forzada por tiempo
    "percentil_std": (5.0, 40.0, "float"),# percentil minimo de volatilidad del spread para operar
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max, percentil_std):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    std_seguro = std.where(std > 0)

    z = (spread - media) / std_seguro

    # Percentil causal (ventana movil trailing de 500 barras) de la
    # desviacion tipica del spread: filtra los tramos "muertos".
    std_pct = std.rolling(500, min_periods=ventana).quantile(percentil_std / 100.0)
    filtro_vol = std > std_pct

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_pct_umbral"] = std_pct
    out["filtro_vol"] = filtro_vol.fillna(False)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max, percentil_std):
    df = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max, percentil_std)

    z_vals = df["z"].values
    filtro_vals = df["filtro_vol"].values
    n = len(df)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue
        fi = bool(filtro_vals[i])

        if posicion == 0:
            if fi and zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= barras_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= barras_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=df.index)
    salidas_largo = pd.Series(salidas_largo, index=df.index)
    entradas_corto = pd.Series(entradas_corto, index=df.index)
    salidas_corto = pd.Series(salidas_corto, index=df.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto