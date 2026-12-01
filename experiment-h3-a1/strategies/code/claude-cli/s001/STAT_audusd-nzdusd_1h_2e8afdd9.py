import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "max_barras": (20, 150, "int"),
    "ventana_regimen": (200, 800, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, salida_z, max_barras, ventana_regimen):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    mediana_desv = desv.rolling(window=ventana_regimen, min_periods=ventana_regimen).median()
    regimen_ok = (desv >= 0.5 * mediana_desv) & (desv <= 2.0 * mediana_desv)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["regimen_ok"] = regimen_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, max_barras, ventana_regimen):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, max_barras, ventana_regimen)

    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z) & regimen_ok & z_valido
    entradas_corto = (z > umbral_z) & regimen_ok & z_valido

    # Aseguramos exclusividad (no deberían solaparse por construcción, pero por seguridad)
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    # Salidas por reversión a la media o por ruptura estructural.
    # El stop temporal (max_barras en posición) se maneja contando barras
    # transcurridas desde la última entrada activa, de forma causal.
    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = z.index
    for i in range(n):
        zi = z.iloc[i]
        valido = bool(z_valido.iloc[i])

        if en_largo:
            barras_en_pos += 1
            salir = False
            if valido and abs(zi) < salida_z:
                salir = True
            elif valido and abs(zi) > 4.0:
                salir = True
            elif barras_en_pos >= max_barras:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0

        elif en_corto:
            barras_en_pos += 1
            salir = False
            if valido and abs(zi) < salida_z:
                salir = True
            elif valido and abs(zi) > 4.0:
                salir = True
            elif barras_en_pos >= max_barras:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        # Procesar entradas después de evaluar salidas de esta misma barra,
        # solo si no estamos ya en una posición.
        if not en_largo and not en_corto:
            if bool(entradas_largo.iloc[i]):
                en_largo = True
                barras_en_pos = 0
            elif bool(entradas_corto.iloc[i]):
                en_corto = True
                barras_en_pos = 0
        else:
            # Si seguimos en posición, no se generan nuevas entradas en esta barra.
            entradas_largo.iloc[i] = False
            entradas_corto.iloc[i] = False

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto