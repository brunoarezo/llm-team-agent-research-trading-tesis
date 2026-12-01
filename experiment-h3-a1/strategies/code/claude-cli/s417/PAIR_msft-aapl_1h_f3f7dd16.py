import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (15, 150, "int"),
    "umbral_z": (0.8, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desvio = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (log_ratio - media) / desvio.replace(0, np.nan)
    z_prev = z.shift(1)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desvio": desvio,
            "z": z,
            "z_prev": z_prev,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & z_prev.notna()

    # Largo el spread: MSFT infravalorado frente a AAPL (z muy negativo) y empieza a girar al alza.
    cond_entrada_largo = valid & (z < -umbral_z) & (z > z_prev)
    # Corto el spread: simétrico, MSFT sobrevalorado frente a AAPL (z muy positivo) y empieza a girar a la baja.
    cond_entrada_corto = valid & (z > umbral_z) & (z < z_prev)

    # Salidas por convergencia:
    # largo converge cuando z recupera por encima de -umbral_salida.
    cond_salida_largo_conv = valid & (z > -umbral_salida)
    # corto converge cuando z cae por debajo de umbral_salida.
    cond_salida_corto_conv = valid & (z < umbral_salida)

    estado = 0  # 0 = sin posicion, 1 = largo, -1 = corto
    barras_en_pos = 0

    for i in range(n):
        if not valid.iloc[i]:
            continue

        if estado == 0:
            if cond_entrada_largo.iloc[i]:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif cond_entrada_corto.iloc[i]:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if cond_salida_largo_conv.iloc[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if cond_salida_corto_conv.iloc[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto