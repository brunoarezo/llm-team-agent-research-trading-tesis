import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 180, "int"),
    "umbral_z_entrada": (1.5, 3.5, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "umbral_z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _spread_y_z(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]
    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0, np.nan)
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    spread, media, desv, z = _spread_y_z(df_a, df_b, ventana)
    z_prev = z.shift(1)
    girando_al_alza = z_prev < z
    girando_a_la_baja = z_prev > z

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    out["girando_al_alza"] = girando_al_alza
    out["girando_a_la_baja"] = girando_a_la_baja
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    spread, media, desv, z = _spread_y_z(df_a, df_b, ventana)
    z_prev = z.shift(1)

    valido = z.notna() & z_prev.notna()

    girando_al_alza = (z_prev < z) & valido
    girando_a_la_baja = (z_prev > z) & valido

    entradas_largo = valido & (z < -umbral_z_entrada) & girando_al_alza
    entradas_corto = valido & (z > umbral_z_entrada) & girando_a_la_baja

    # Exclusividad estricta: si por algún motivo coincidieran, se anulan ambas.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    abs_z = z.abs()
    salida_por_reversion = abs_z <= umbral_z_salida
    salida_por_stop = abs_z > umbral_z_stop

    # Conteo de barras mantenidas desde la última entrada, sin usar información futura.
    n = len(z)
    barras_en_largo = pd.Series(0, index=z.index, dtype=float)
    barras_en_corto = pd.Series(0, index=z.index, dtype=float)

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_rev_arr = salida_por_reversion.fillna(False).to_numpy()
    salida_stop_arr = salida_por_stop.fillna(False).to_numpy()
    valido_arr = valido.to_numpy()

    for i in range(n):
        if en_largo:
            contador_largo += 1
            if (salida_rev_arr[i] or salida_stop_arr[i] or contador_largo >= hold_max) and valido_arr[i]:
                salidas_largo_arr[i] = True
                en_largo = False
                contador_largo = 0
        if en_corto:
            contador_corto += 1
            if (salida_rev_arr[i] or salida_stop_arr[i] or contador_corto >= hold_max) and valido_arr[i]:
                salidas_corto_arr[i] = True
                en_corto = False
                contador_corto = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                contador_largo = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                contador_corto = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto