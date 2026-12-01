import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "k_momentum": (2, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, k_momentum, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desviacion_segura = desviacion.replace(0.0, np.nan)
    z = (spread - media) / desviacion_segura

    ret_a = log_a.diff(k_momentum)
    ret_b = log_b.diff(k_momentum)

    signo_a = np.sign(ret_a)
    signo_b = np.sign(ret_b)
    choque_comun_dolar = (signo_a == signo_b) & (signo_a != 0) & (signo_b != 0)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desviacion_spread"] = desviacion
    out["z_score"] = z
    out["ret_pata_a"] = ret_a
    out["ret_pata_b"] = ret_b
    out["choque_comun_dolar"] = choque_comun_dolar
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, k_momentum, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, k_momentum, hold_max)
    z = ind["z_score"]
    choque = ind["choque_comun_dolar"]

    z_valido = z.notna()

    spread_barato = (z < -umbral_z) & choque & z_valido
    spread_caro = (z > umbral_z) & choque & z_valido
    vuelta_media = (z.abs() < umbral_salida_z) & z_valido

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    entrada_largo_arr = entradas_largo.to_numpy().copy()
    salida_largo_arr = salidas_largo.to_numpy().copy()
    entrada_corto_arr = entradas_corto.to_numpy().copy()
    salida_corto_arr = salidas_corto.to_numpy().copy()

    barato_arr = spread_barato.to_numpy()
    caro_arr = spread_caro.to_numpy()
    vuelta_arr = vuelta_media.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 0:
            if barato_arr[i]:
                entrada_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_arr[i]:
                entrada_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = vuelta_arr[i]
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salida_largo_arr[i] = True
                else:
                    salida_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entrada_largo_arr, index=idx)
    salidas_largo = pd.Series(salida_largo_arr, index=idx)
    entradas_corto = pd.Series(entrada_corto_arr, index=idx)
    salidas_corto = pd.Series(salida_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto