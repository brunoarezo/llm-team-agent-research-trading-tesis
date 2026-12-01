import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (48, 168, "int"),
    "z_entrada": (0.8, 2.2, "float"),
    "z_salida": (0.1, 0.6, "float"),
    "z_stop": (2.2, 4.0, "float"),
    "horas_max": (12, 30, "int"),
}


def _hora_baja_liquidez(index):
    horas = index.hour
    return (horas >= 21) | (horas < 6)


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, horas_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    ventana_liquidez = pd.Series(_hora_baja_liquidez(spread.index), index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["baja_liquidez"] = ventana_liquidez

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, horas_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, horas_max)
    z = ind["z"]
    baja_liquidez = ind["baja_liquidez"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valido = z.notna()

    # Condiciones de entrada: solo en barras de baja liquidez y z-score valido
    cond_largo = z_valido & baja_liquidez & (z < -z_entrada)
    cond_corto = z_valido & baja_liquidez & (z > z_entrada)

    # Condiciones de salida por reversion a la media
    cond_salida_z = z_valido & (z.abs() < z_salida)

    # Condiciones de salida por stop (dislocacion se agranda en vez de revertir)
    cond_stop = z_valido & (z.abs() > z_stop)

    en_posicion_largo = False
    en_posicion_corto = False
    barras_en_pos = 0

    for i in range(n):
        z_ok = z_valido.iloc[i]

        if en_posicion_largo:
            barras_en_pos += 1
            salir = False
            if z_ok and (cond_salida_z.iloc[i] or cond_stop.iloc[i]):
                salir = True
            elif barras_en_pos >= horas_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_posicion_largo = False
                barras_en_pos = 0
            continue

        if en_posicion_corto:
            barras_en_pos += 1
            salir = False
            if z_ok and (cond_salida_z.iloc[i] or cond_stop.iloc[i]):
                salir = True
            elif barras_en_pos >= horas_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_posicion_corto = False
                barras_en_pos = 0
            continue

        # Sin posicion abierta: evaluar nueva entrada (mutuamente excluyente)
        if cond_largo.iloc[i]:
            entradas_largo.iloc[i] = True
            en_posicion_largo = True
            barras_en_pos = 0
        elif cond_corto.iloc[i]:
            entradas_corto.iloc[i] = True
            en_posicion_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto