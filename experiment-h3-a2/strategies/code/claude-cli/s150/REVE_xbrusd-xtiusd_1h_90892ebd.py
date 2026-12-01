import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_larga": (250, 800, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (24, 240, "int"),
}


def indicators(df_a, df_b, ventana, ventana_larga, umbral_z, umbral_z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    media_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desv_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    desplazamiento_regimen = (media - media_larga).abs()
    umbral_regimen = desv_larga  # múltiplo D fijo = 1 desviación larga; ver nota abajo

    regimen_estable = desplazamiento_regimen < umbral_regimen

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["desplazamiento_regimen"] = desplazamiento_regimen
    out["regimen_estable"] = regimen_estable

    return out


def generate_signals(df_a, df_b, ventana, ventana_larga, umbral_z, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_larga, umbral_z, umbral_z_salida, hold_max)

    z = ind["z"]
    regimen_estable = ind["regimen_estable"]

    valido = z.notna() & regimen_estable

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    # Salida por reversión: |z| por debajo del umbral de salida (no depende de estar en régimen estable,
    # ya que si el régimen se rompe también queremos poder cerrar por convergencia de z).
    z_valido = z.notna()
    salida_por_z = z_valido & (z.abs() < umbral_z_salida)

    # Simulación secuencial de la posición para aplicar salida por z o por tiempo máximo en posición
    # (hold_max), sin usar información futura: en cada barra solo se conoce el estado hasta esa barra.
    n = len(z)
    idx = z.index

    en_largo = np.zeros(n, dtype=bool)
    en_corto = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_por_z_arr = salida_por_z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        salir = False
        if posicion == 1:
            barras_en_posicion += 1
            if salida_por_z_arr[i] or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
                salir = True
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_por_z_arr[i] or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
                salir = True

        if posicion == 0 and not salir:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_posicion = 0

    entradas_largo_final = pd.Series(entradas_largo_arr, index=idx) & (
        pd.Series(entradas_largo_arr, index=idx) & ~pd.Series(entradas_corto_arr, index=idx)
    )
    entradas_corto_final = pd.Series(entradas_corto_arr, index=idx) & ~pd.Series(entradas_largo_arr, index=idx)

    # Las entradas reales solo cuentan cuando estaba plano en ese instante; reconstruimos
    # respetando la exclusión mutua ya garantizada por entradas_largo/entradas_corto (z no puede
    # ser simultáneamente < -umbral y > +umbral), y evitamos reentradas mientras hay posición
    # abierta usando la misma simulación secuencial.
    entradas_largo_out = np.zeros(n, dtype=bool)
    entradas_corto_out = np.zeros(n, dtype=bool)
    salidas_largo_out = np.zeros(n, dtype=bool)
    salidas_corto_out = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_posicion = 0
    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            if salida_por_z_arr[i] or barras_en_posicion >= hold_max:
                salidas_largo_out[i] = True
                posicion = 0
                barras_en_posicion = 0
                continue
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_por_z_arr[i] or barras_en_posicion >= hold_max:
                salidas_corto_out[i] = True
                posicion = 0
                barras_en_posicion = 0
                continue

        if posicion == 0:
            if entradas_largo_arr[i]:
                entradas_largo_out[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i]:
                entradas_corto_out[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo_res = pd.Series(entradas_largo_out, index=idx)
    entradas_corto_res = pd.Series(entradas_corto_out, index=idx)
    salidas_largo_res = pd.Series(salidas_largo_out, index=idx)
    salidas_corto_res = pd.Series(salidas_corto_out, index=idx)

    return entradas_largo_res, salidas_largo_res, entradas_corto_res, salidas_corto_res