import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "max_barras": (10, 120, "int"),
    "percentil_vol": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, percentil_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    # Percentil histórico (expandido, solo con datos pasados) de la desviación
    # típica de la ventana, para filtrar spreads "muertos".
    umbral_desv = desv.expanding(min_periods=ventana).quantile(percentil_vol / 100.0)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["umbral_desv"] = umbral_desv
    out["desv_activa"] = desv > umbral_desv

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, percentil_vol):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, percentil_vol)

    z = ind["z"]
    desv_activa = ind["desv_activa"].fillna(False)

    valido = z.notna() & desv_activa

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    # Salidas por reversión a la media o por ruptura estructural del anclaje.
    salida_reversion = z.abs() < umbral_salida
    salida_ruptura = z.abs() > 3.5
    salida_z = (salida_reversion | salida_ruptura) & z.notna()

    salidas_largo = salida_z.copy()
    salidas_corto = salida_z.copy()

    # Salida por tiempo máximo en posición: se simula el conteo de barras
    # desde la última entrada, usando solo información pasada (sin lookahead).
    n = len(z)
    idx = z.index
    barras_en_largo = np.zeros(n, dtype=int)
    barras_en_corto = np.zeros(n, dtype=int)

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    sal_largo_tiempo = np.zeros(n, dtype=bool)
    sal_corto_tiempo = np.zeros(n, dtype=bool)

    ent_l = entradas_largo.to_numpy()
    ent_c = entradas_corto.to_numpy()
    sal_l = salidas_largo.to_numpy()
    sal_c = salidas_corto.to_numpy()

    for i in range(n):
        # Actualizar estado LARGO
        if en_largo:
            contador_largo += 1
            if sal_l[i] or contador_largo >= max_barras:
                if not sal_l[i] and contador_largo >= max_barras:
                    sal_largo_tiempo[i] = True
                en_largo = False
                contador_largo = 0
        if (not en_largo) and ent_l[i] and not ent_c[i]:
            en_largo = True
            contador_largo = 0

        # Actualizar estado CORTO
        if en_corto:
            contador_corto += 1
            if sal_c[i] or contador_corto >= max_barras:
                if not sal_c[i] and contador_corto >= max_barras:
                    sal_corto_tiempo[i] = True
                en_corto = False
                contador_corto = 0
        if (not en_corto) and ent_c[i] and not ent_l[i]:
            en_corto = True
            contador_corto = 0

    salidas_largo = salidas_largo | pd.Series(sal_largo_tiempo, index=idx)
    salidas_corto = salidas_corto | pd.Series(sal_corto_tiempo, index=idx)

    # Exclusividad estricta: si coinciden entrada largo y corto en la misma
    # barra (no debería pasar por construcción, z no puede ser < -k y > k a
    # la vez, pero se blinda igualmente), se anulan ambas.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto