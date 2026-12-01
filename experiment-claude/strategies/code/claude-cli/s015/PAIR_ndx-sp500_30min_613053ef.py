import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_volumen": (1.2, 3.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_volumen, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desviacion.replace(0.0, np.nan)

    mediana_vol_a = df_a["volume"].rolling(ventana, min_periods=ventana).median()
    mediana_vol_b = df_b["volume"].rolling(ventana, min_periods=ventana).median()

    vol_rel_a = df_a["volume"] / mediana_vol_a.replace(0.0, np.nan)
    vol_rel_b = df_b["volume"] / mediana_vol_b.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["vol_rel_a"] = vol_rel_a
    out["vol_rel_b"] = vol_rel_b

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_volumen, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_volumen, max_barras)

    zscore = ind["zscore"]
    vol_rel_a = ind["vol_rel_a"]
    vol_rel_b = ind["vol_rel_b"]

    valido = zscore.notna() & vol_rel_a.notna() & vol_rel_b.notna()

    # Spread barato: A infravalorado frente a B (comprar A, vender B).
    # La dislocación debe venir de un pico de actividad en B, no en A.
    empuje_en_b = (vol_rel_b > umbral_volumen) & (vol_rel_a <= umbral_volumen)
    entradas_largo = valido & (zscore < -umbral_entrada) & empuje_en_b

    # Spread caro: A sobrevalorado frente a B (vender A, comprar B).
    # La dislocación debe venir de un pico de actividad en A, no en B.
    empuje_en_a = (vol_rel_a > umbral_volumen) & (vol_rel_b <= umbral_volumen)
    entradas_corto = valido & (zscore > umbral_entrada) & empuje_en_a

    # Por construcción empuje_en_a y empuje_en_b son mutuamente excluyentes
    # (no pueden ser ambas True a la vez), y los umbrales de z son opuestos,
    # así que entradas_largo y entradas_corto ya son excluyentes entre sí.

    cruce_a_cero = zscore.abs() < umbral_salida

    n = len(zscore)
    salidas_largo = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    idx = zscore.index
    entradas_largo_np = entradas_largo.to_numpy()
    entradas_corto_np = entradas_corto.to_numpy()
    cruce_np = cruce_a_cero.to_numpy()
    salidas_largo_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_posicion += 1
            if cruce_np[i] or barras_en_posicion >= max_barras:
                salidas_largo_np[i] = True
                en_largo = False
                barras_en_posicion = 0
        elif en_corto:
            barras_en_posicion += 1
            if cruce_np[i] or barras_en_posicion >= max_barras:
                salidas_corto_np[i] = True
                en_corto = False
                barras_en_posicion = 0

        if not en_largo and not en_corto:
            if entradas_largo_np[i]:
                en_largo = True
                barras_en_posicion = 0
            elif entradas_corto_np[i]:
                en_corto = True
                barras_en_posicion = 0

    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    # No se puede entrar y salir del mismo lado en la misma barra si ya
    # se decidió mantener; y las entradas de un lado nunca coinciden con
    # entradas del otro (mutuamente excluyentes por construcción).
    entradas_largo = entradas_largo & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto