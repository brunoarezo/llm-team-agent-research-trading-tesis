import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(ventana).mean()
    std_a = log_a.rolling(ventana).std()
    media_b = log_b.rolling(ventana).mean()
    std_b = log_b.rolling(ventana).std()

    z_a = (log_a - media_a) / std_a
    z_b = (log_b - media_b) / std_b

    spread = z_a - z_b
    media_spread = spread.rolling(ventana).mean()
    std_spread = spread.rolling(ventana).std()
    z_spread = (spread - media_spread) / std_spread

    return spread, z_spread


def indicators(df_a, df_b, ventana, umbral_z):
    spread, z_spread = _spread_zscore(df_a, df_b, ventana)

    ventana_vol = max(int(ventana / 4), 2)
    vol_realizada = spread.rolling(ventana_vol).std()
    vol_mediana = vol_realizada.expanding(min_periods=ventana_vol).median()

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["z_spread"] = z_spread
    df["vol_realizada"] = vol_realizada
    df["vol_mediana"] = vol_mediana
    df["umbral_entrada"] = umbral_z
    return df


def generate_signals(df_a, df_b, ventana, umbral_z):
    df = indicators(df_a, df_b, ventana, umbral_z)

    z = df["z_spread"]
    vol_ok = df["vol_realizada"] <= (2.0 * df["vol_mediana"])

    banda_salida = 0.3
    stop_z = 2.0 * umbral_z
    n_barras_max = max(int(ventana / 2), 5)

    valido = z.notna() & vol_ok

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    # Nunca simultáneas (condiciones mutuamente excluyentes por construcción,
    # pero se fuerza explícitamente para mayor seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    dentro_banda = z.abs() <= banda_salida
    stop_largo = z <= -stop_z
    stop_corto = z >= stop_z

    n = len(df)
    salidas_largo = pd.Series(False, index=df.index)
    salidas_corto = pd.Series(False, index=df.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df.index
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    dentro_banda_arr = dentro_banda.fillna(False).to_numpy()
    stop_largo_arr = stop_largo.fillna(False).to_numpy()
    stop_corto_arr = stop_corto.fillna(False).to_numpy()
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if dentro_banda_arr[i] or stop_largo_arr[i] or barras_en_pos >= n_barras_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if dentro_banda_arr[i] or stop_corto_arr[i] or barras_en_pos >= n_barras_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0
        else:
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto