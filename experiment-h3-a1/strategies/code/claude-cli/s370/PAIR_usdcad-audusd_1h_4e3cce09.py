import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (50, 400, "int"),
    "ventana_z": (10, 80, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.2, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana_larga, ventana_z, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media_larga = log_ratio.rolling(ventana_larga, min_periods=ventana_larga).mean()
    residuo = log_ratio - media_larga

    media_residuo = residuo.rolling(ventana_z, min_periods=ventana_z).mean()
    desv_residuo = residuo.rolling(ventana_z, min_periods=ventana_z).std()

    z = (residuo - media_residuo) / desv_residuo.replace(0, np.nan)

    residuo_prev = residuo.shift(1)
    residuo_subiendo = residuo > residuo_prev
    residuo_bajando = residuo < residuo_prev

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media_larga"] = media_larga
    out["residuo"] = residuo
    out["media_residuo"] = media_residuo
    out["desv_residuo"] = desv_residuo
    out["z"] = z
    out["residuo_subiendo"] = residuo_subiendo
    out["residuo_bajando"] = residuo_bajando

    return out


def generate_signals(df_a, df_b, ventana_larga, ventana_z, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, ventana_z, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    residuo_subiendo = ind["residuo_subiendo"]
    residuo_bajando = ind["residuo_bajando"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    sub_vals = residuo_subiendo.to_numpy()
    baj_vals = residuo_bajando.to_numpy()

    en_largo_arr = np.zeros(n, dtype=bool)
    en_corto_arr = np.zeros(n, dtype=bool)
    entr_largo_arr = np.zeros(n, dtype=bool)
    sal_largo_arr = np.zeros(n, dtype=bool)
    entr_corto_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        sub_i = sub_vals[i]
        baj_i = baj_vals[i]

        valido = not np.isnan(zi)

        if posicion == 0:
            if valido:
                # Entrada largo: spread barato, z muy negativo, residuo dejando de ampliarse hacia abajo
                if zi < -umbral_entrada and sub_i:
                    entr_largo_arr[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                # Entrada corto: spread caro, z muy positivo, residuo dejando de ampliarse hacia arriba
                elif zi > umbral_entrada and baj_i:
                    entr_corto_arr[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            en_largo_arr[i] = True
            salir = False
            if valido and zi > -umbral_salida:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True
            if salir:
                sal_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            en_corto_arr[i] = True
            salir = False
            if valido and zi < umbral_salida:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True
            if salir:
                sal_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entr_largo_arr, index=idx)
    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    entradas_corto = pd.Series(entr_corto_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto