import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    # df_a = usdcad, df_b = audusd
    r = df_a["close"] / df_b["close"]

    m = r.rolling(window=ventana, min_periods=ventana).mean()
    s = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - m) / s
    z_prev = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = r
    out["media"] = m
    out["desvio"] = s
    out["zscore"] = z
    out["zscore_prev"] = z_prev
    out["umbral_entrada"] = umbral_z_entrada
    out["umbral_salida"] = umbral_z_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max)
    z = ind["zscore"]
    z_prev = ind["zscore_prev"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & z_prev.notna()

    # Primer cruce hacia abajo por debajo de -umbral_z_entrada -> spread barato -> largo
    cruce_largo = valid & (z < -umbral_z_entrada) & (z_prev >= -umbral_z_entrada)
    # Primer cruce hacia arriba por encima de +umbral_z_entrada -> spread caro -> corto
    cruce_corto = valid & (z > umbral_z_entrada) & (z_prev <= umbral_z_entrada)

    entradas_largo = cruce_largo & (~cruce_corto)
    entradas_corto = cruce_corto & (~cruce_largo)

    # Simulación secuencial de estado para determinar salidas por cruce de media
    # o por tiempo máximo en la posición (hold_max barras).
    z_vals = z.to_numpy()
    z_valid = valid.to_numpy()
    entra_largo_vals = entradas_largo.to_numpy()
    entra_corto_vals = entradas_corto.to_numpy()

    sal_largo_vals = np.zeros(n, dtype=bool)
    sal_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = fuera, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            zi = z_vals[i]
            zi_ok = z_valid[i]
            salir_por_z = zi_ok and (abs(zi) <= umbral_z_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_z or salir_por_tiempo:
                sal_largo_vals[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            zi = z_vals[i]
            zi_ok = z_valid[i]
            salir_por_z = zi_ok and (abs(zi) <= umbral_z_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_z or salir_por_tiempo:
                sal_corto_vals[i] = True
                posicion = 0
                barras_en_posicion = 0

        # Entrar solo si estamos fuera de posición (evita solaparse con una salida
        # que acaba de ocurrir en esta misma barra)
        if posicion == 0:
            if entra_largo_vals[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entra_corto_vals[i]:
                posicion = -1
                barras_en_posicion = 0

    salidas_largo = pd.Series(sal_largo_vals, index=idx)
    salidas_corto = pd.Series(sal_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto