import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "frac_salida": (0.1, 0.9, "float"),
    "vol_min": (0.001, 0.05, "float"),
    "max_hold": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, frac_salida, vol_min, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    log_ratio = np.log(ratio)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desviacion

    z_exit_nivel = umbral_entrada * frac_salida
    filtro_amplitud = desviacion > vol_min

    out = pd.DataFrame(index=log_ratio.index)
    out["ratio"] = ratio
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["filtro_amplitud"] = filtro_amplitud
    out["z_exit_nivel"] = z_exit_nivel
    out["umbral_entrada"] = umbral_entrada
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, frac_salida, vol_min, max_hold):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, frac_salida, vol_min, max_hold)

    zscore = ind["zscore"]
    filtro_amplitud = ind["filtro_amplitud"]
    z_exit_nivel = umbral_entrada * frac_salida

    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    filtro_vals = filtro_amplitud.to_numpy()

    posicion = 0  # 0 plano, 1 largo del spread, -1 corto del spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]
        if pd.isna(z):
            continue

        vol_ok = bool(filtro_vals[i]) if not pd.isna(filtro_vals[i]) else False

        if posicion == 0:
            if vol_ok and z < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vol_ok and z > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if z > -z_exit_nivel or barras_en_posicion >= max_hold:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if z < z_exit_nivel or barras_en_posicion >= max_hold:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto