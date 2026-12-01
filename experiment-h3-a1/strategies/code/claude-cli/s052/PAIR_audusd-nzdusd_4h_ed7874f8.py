import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_stop": (2.0, 5.0, "float"),
    "max_barras": (10, 60, "int"),
    "vol_ratio_max": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_stop, max_barras, vol_ratio_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv

    # ventanas de volatilidad derivadas de "ventana" (no son parametros libres
    # adicionales): una corta para la vol realizada reciente y una larga para
    # su mediana de referencia estructural.
    ventana_vol_corta = max(5, ventana // 3)
    ventana_vol_larga = max(ventana_vol_corta + 1, ventana * 4)

    ret_spread = spread.diff()
    vol_corta = ret_spread.rolling(window=ventana_vol_corta, min_periods=ventana_vol_corta).std()
    vol_larga_mediana = vol_corta.rolling(window=ventana_vol_larga, min_periods=ventana_vol_larga).median()
    vol_ratio = vol_corta / vol_larga_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["vol_corta"] = vol_corta
    out["vol_larga_mediana"] = vol_larga_mediana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_stop, max_barras, vol_ratio_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_stop, max_barras, vol_ratio_max)
    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    index = df_a.index
    n = len(index)

    filtro_vol_ok = (vol_ratio <= vol_ratio_max) & vol_ratio.notna()

    z_vals = zscore.to_numpy()
    vol_ok_vals = filtro_vol_ok.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        if np.isnan(z):
            continue
        vol_ok = bool(vol_ok_vals[i])

        if posicion == 0:
            if vol_ok and z <= -umbral_z:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif vol_ok and z >= umbral_z:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if z >= 0.0 or z <= -umbral_stop or barras_en_pos >= max_barras:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if z <= 0.0 or z >= umbral_stop or barras_en_pos >= max_barras:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=index)
    salidas_largo = pd.Series(salidas_largo_arr, index=index)
    entradas_corto = pd.Series(entradas_corto_arr, index=index)
    salidas_corto = pd.Series(salidas_corto_arr, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto