import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (30, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "barras_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    std = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    media_prev = media.shift(1)
    std_prev = std.shift(1)
    log_ratio_prev = log_ratio.shift(1)

    z = (log_ratio_prev - media_prev) / std_prev

    std_min_reciente = std_prev.rolling(window=ventana_z, min_periods=ventana_z).min()
    vol_ok = std_prev > std_min_reciente

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_min_reciente"] = std_min_reciente
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, barras_max):
    ind = indicators(df_a, df_b, ventana_z, z_entrada, z_salida, barras_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(df_a)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]

        if pd.isna(zi) or not voli:
            # sin informacion valida: si estamos en posicion, mantenemos conteo
            if posicion != 0:
                barras_en_pos += 1
            continue

        quiere_entrar_largo = zi < -z_entrada
        quiere_entrar_corto = zi > z_entrada
        quiere_salir_por_z = abs(zi) < z_salida

        if posicion == 1:
            barras_en_pos += 1
            salir_tiempo = barras_en_pos >= barras_max
            # giro directo: la senal pide entrar en corto mientras estamos largos.
            # Debemos salir de largo en esta misma barra (antes/junto con la
            # entrada en corto) para no perder la operacion.
            if quiere_entrar_corto:
                salidas_largo.iloc[i] = True
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
            elif quiere_salir_por_z or salir_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            # si no sale, sigue largo
        elif posicion == -1:
            barras_en_pos += 1
            salir_tiempo = barras_en_pos >= barras_max
            if quiere_entrar_largo:
                salidas_corto.iloc[i] = True
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif quiere_salir_por_z or salir_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        else:
            # plano: podemos entrar
            if quiere_entrar_largo and not quiere_entrar_corto:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif quiere_entrar_corto and not quiere_entrar_largo:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto