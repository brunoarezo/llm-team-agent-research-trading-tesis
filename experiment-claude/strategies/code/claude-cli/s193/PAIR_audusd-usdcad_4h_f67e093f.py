import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "pend_max": (0.005, 0.10, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a + log_b
    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv
    pendiente = media.diff() / desv
    return s, media, desv, z, pendiente


def indicators(df_a, df_b, ventana, entry_z, exit_z, pend_max, hold_max):
    s, media, desv, z, pendiente = _spread_stats(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["log_producto"] = s
    out["media"] = media
    out["desviacion"] = desv
    out["z"] = z
    out["pendiente_media"] = pendiente
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, pend_max, hold_max):
    s, media, desv, z, pendiente = _spread_stats(df_a, df_b, ventana)

    valido = z.notna() & pendiente.notna()
    pendiente_ok = pendiente.abs() < pend_max

    entradas_largo = valido & pendiente_ok & (z < -entry_z)
    entradas_corto = valido & pendiente_ok & (z > entry_z)

    # Aseguramos exclusividad mutua (no deberían solaparse, pero por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salida_por_z = valido & (z.abs() < exit_z)

    # Conteo de barras en posición desde la última entrada, sin usar información futura.
    n = len(z)
    barras_en_pos = np.zeros(n, dtype=float)
    en_largo = False
    en_corto = False
    contador = 0

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_z_arr = salida_por_z.to_numpy()

    for i in range(n):
        if en_largo or en_corto:
            contador += 1
            salir_por_tiempo = contador >= hold_max
            salir = bool(salida_z_arr[i]) or salir_por_tiempo
            if en_largo:
                salidas_largo_arr[i] = salir
            else:
                salidas_corto_arr[i] = salir
            if salir:
                en_largo = False
                en_corto = False
                contador = 0
        else:
            if entradas_largo_arr[i]:
                en_largo = True
                contador = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                contador = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto