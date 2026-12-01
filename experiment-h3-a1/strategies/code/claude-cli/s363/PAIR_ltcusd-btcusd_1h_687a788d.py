import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "vol_min": (0.5, 1.5, "float"),
    "hold_max": (24, 400, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    desv_mediana = desv.rolling(window=200, min_periods=200).median()
    vol_ok = desv >= (vol_min * desv_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    valido = z.notna() & vol_ok

    entradas_largo = valido & (z <= -umbral_z_entrada)
    entradas_corto = valido & (z >= umbral_z_entrada)

    # Exclusividad por construcción: no pueden darse ambas a la vez
    # (z no puede ser simultáneamente <= -umbral y >= +umbral, con umbral > 0).

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.to_numpy()
    entradas_largo_vals = entradas_largo.to_numpy()
    entradas_corto_vals = entradas_corto.to_numpy()

    sal_largo_vals = np.zeros(n, dtype=bool)
    sal_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        z_valido = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            converge = z_valido and (abs(zi) <= umbral_z_salida)
            tiempo = barras_en_pos >= hold_max
            if converge or tiempo:
                sal_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            converge = z_valido and (abs(zi) <= umbral_z_salida)
            tiempo = barras_en_pos >= hold_max
            if converge or tiempo:
                sal_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sal_largo_vals, index=z.index)
    salidas_corto = pd.Series(sal_corto_vals, index=z.index)

    # Las entradas solo deben considerarse válidas cuando no hay posición
    # abierta previamente en la misma dirección contraria; dado que el motor
    # gestiona el estado de posición, devolvemos las señales de entrada en
    # crudo (ya mutuamente excluyentes por el filtro de z) y las de salida
    # calculadas según el estado simulado arriba.
    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto