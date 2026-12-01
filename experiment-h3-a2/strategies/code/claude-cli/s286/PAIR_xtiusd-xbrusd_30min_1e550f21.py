import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_act": (0.5, 2.5, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 96, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_act, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    s = np.log(close_a) - np.log(close_b)
    media_s = s.rolling(ventana_z, min_periods=ventana_z).mean()
    desv_s = s.rolling(ventana_z, min_periods=ventana_z).std()
    z_precio = (s - media_s) / desv_s

    a_t = np.log(vol_a + 1.0) - np.log(vol_b + 1.0)
    media_a = a_t.rolling(ventana_z, min_periods=ventana_z).mean()
    desv_a = a_t.rolling(ventana_z, min_periods=ventana_z).std()
    z_act = (a_t - media_a) / desv_a

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["media_s"] = media_s
    out["desv_s"] = desv_s
    out["z_precio"] = z_precio
    out["a_t"] = a_t
    out["media_a"] = media_a
    out["desv_a"] = desv_a
    out["z_act"] = z_act
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_act, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_act, umbral_salida, hold_max)
    z_precio = ind["z_precio"]
    z_act = ind["z_act"]

    valido = z_precio.notna() & z_act.notna()

    entradas_largo = valido & (z_precio <= -umbral_z) & (z_act >= umbral_act)
    entradas_corto = valido & (z_precio >= umbral_z) & (z_act >= umbral_act)

    salida_base = valido & (z_precio.abs() <= umbral_salida)

    n = len(z_precio)
    salidas_largo = pd.Series(False, index=z_precio.index)
    salidas_corto = pd.Series(False, index=z_precio.index)

    idx = z_precio.index
    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            cerrar = salida_base.iloc[i] or (barras_en_pos >= hold_max)
            if cerrar:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            cerrar = salida_base.iloc[i] or (barras_en_pos >= hold_max)
            if cerrar:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo.iloc[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto.iloc[i]:
                en_corto = True
                barras_en_pos = 0

    entradas_largo = entradas_largo & (~en_corto_mask if False else True)

    # Asegurar exclusividad: no permitir entrada si ya hay posición abierta
    # (se controla mediante el bucle de estado; aquí solo garantizamos
    # que entradas_largo y entradas_corto no coincidan en la misma barra)
    solapadas = entradas_largo & entradas_corto
    if solapadas.any():
        entradas_largo = entradas_largo & ~solapadas
        entradas_corto = entradas_corto & ~solapadas

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto