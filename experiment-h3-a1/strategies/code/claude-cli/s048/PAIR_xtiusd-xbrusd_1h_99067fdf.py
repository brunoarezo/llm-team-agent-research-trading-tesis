import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hora_inicio": (7, 12, "int"),
    "duracion_horas": (2, 8, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hora_inicio, duracion_horas, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=int(ventana), min_periods=int(ventana)).mean()
    desv = spread.rolling(window=int(ventana), min_periods=int(ventana)).std(ddof=0)

    z = (spread - media) / desv

    hora = pd.Series(idx.hour, index=idx)
    ini = int(hora_inicio) % 24
    dur = int(duracion_horas)
    offset = (hora - ini) % 24
    en_ventana = offset < dur

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_ventana"] = en_ventana

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hora_inicio, duracion_horas, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hora_inicio, duracion_horas, hold_max)
    idx = ind.index

    z = ind["z"]
    en_ventana = ind["en_ventana"]

    z_valid = z.notna()

    entradas_largo = (z <= -umbral_entrada) & en_ventana & z_valid
    entradas_corto = (z >= umbral_entrada) & en_ventana & z_valid

    # Aseguramos exclusividad (por construcción no pueden coincidir, pero por robustez)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_out = pd.Series(False, index=idx)
    entradas_corto_out = pd.Series(False, index=idx)

    hold_max_int = int(hold_max)

    for i in range(len(idx)):
        z_i = z.iloc[i]
        z_ok = not pd.isna(z_i)

        salida_l = False
        salida_c = False

        if en_largo:
            barras_en_pos += 1
            if (z_ok and abs(z_i) <= umbral_salida) or (barras_en_pos >= hold_max_int):
                salida_l = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if (z_ok and abs(z_i) <= umbral_salida) or (barras_en_pos >= hold_max_int):
                salida_c = True
                en_corto = False
                barras_en_pos = 0

        salidas_largo.iloc[i] = salida_l
        salidas_corto.iloc[i] = salida_c

        entra_l = False
        entra_c = False

        if not en_largo and not en_corto:
            if entradas_largo.iloc[i]:
                entra_l = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto.iloc[i]:
                entra_c = True
                en_corto = True
                barras_en_pos = 0

        entradas_largo_out.iloc[i] = entra_l
        entradas_corto_out.iloc[i] = entra_c

    return entradas_largo_out, salidas_largo, entradas_corto_out, salidas_corto