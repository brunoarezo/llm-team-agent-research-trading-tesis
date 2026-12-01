import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "percentil_vol": (70, 95, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv

    ventana_larga = ventana * 3
    # percentil histórico de la propia desviación típica, calculado solo con datos pasados
    rango_percentil = percentil_vol / 100.0
    umbral_desv = desv.rolling(window=ventana_larga, min_periods=ventana_larga).quantile(rango_percentil)

    regimen_normal = desv <= umbral_desv

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    out["umbral_desv_historico"] = umbral_desv
    out["regimen_normal"] = regimen_normal

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol)

    z = ind["z_score"]
    regimen_normal = ind["regimen_normal"].fillna(False)

    valido = z.notna() & regimen_normal

    entradas_largo = valido & (z < -umbral_entrada)
    entradas_corto = valido & (z > umbral_entrada)

    # Salida por ancla: el z ha vuelto a la zona neutra
    salida_por_ancla = z.abs() < umbral_salida
    salida_por_ancla = salida_por_ancla.fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_ancla_arr = salida_por_ancla.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            if salida_ancla_arr[i] or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_ancla_arr[i] or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if entradas_largo_arr[i] and not entradas_corto_arr[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i] and not entradas_largo_arr[i]:
                posicion = -1
                barras_en_posicion = 0

    # Las entradas efectivas solo cuentan cuando estábamos planos en esa barra
    # (recalculamos respetando exclusividad y que no se reentre estando en posición)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_posicion = 0
    for i in range(n):
        salio_esta_barra = False
        if posicion == 1:
            barras_en_posicion += 1
            if salida_ancla_arr[i] or barras_en_posicion >= hold_max:
                posicion = 0
                barras_en_posicion = 0
                salio_esta_barra = True
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_ancla_arr[i] or barras_en_posicion >= hold_max:
                posicion = 0
                barras_en_posicion = 0
                salio_esta_barra = True

        if posicion == 0 and not salio_esta_barra:
            if entradas_largo_arr[i] and not entradas_corto_arr[i]:
                entradas_largo_final[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i] and not entradas_largo_arr[i]:
                entradas_corto_final[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo_out = pd.Series(entradas_largo_final, index=idx)
    salidas_largo_out = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto_out = pd.Series(entradas_corto_final, index=idx)
    salidas_corto_out = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out