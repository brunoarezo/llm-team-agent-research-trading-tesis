import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "pendiente_max": (0.05, 1.0, "float"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, pendiente_max, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    d = close_a - close_b
    media_larga = d.rolling(ventana, min_periods=ventana).mean()
    sigma = d.rolling(ventana, min_periods=ventana).std()

    medio = max(int(ventana // 2), 1)
    media_larga_desplazada = media_larga.shift(medio)
    pendiente = (media_larga - media_larga_desplazada).abs()
    pendiente_norm = pendiente / sigma

    z = (d - media_larga) / sigma

    plano = pendiente_norm < pendiente_max

    out = pd.DataFrame(
        {
            "spread": d,
            "media_larga": media_larga,
            "sigma": sigma,
            "pendiente_norm": pendiente_norm,
            "z": z,
            "filtro_plano": plano,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, pendiente_max, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, pendiente_max, z_entrada, z_salida, hold_max)
    z = ind["z"]
    plano = ind["filtro_plano"]
    valid = z.notna() & plano.notna()

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    plano_vals = plano.values
    valid_vals = valid.values

    position = 0  # 0: plano, 1: largo spread, -1: corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        anclado = bool(plano_vals[i])

        if position == 0:
            if anclado and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif anclado and zi > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salida_por_reversion = abs(zi) < z_salida
            salida_por_tiempo = bars_in_pos >= hold_max

            if position == 1 and (salida_por_reversion or salida_por_tiempo):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (salida_por_reversion or salida_por_tiempo):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto