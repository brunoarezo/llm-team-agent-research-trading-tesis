import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "min_vol_rel": (0.3, 1.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, min_vol_rel):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv

    # Mediana de referencia de la propia desviación, calculada de forma
    # expansiva y usando solo información hasta la barra actual (sin mirar
    # el futuro): mediana móvil de desv sobre la misma ventana.
    desv_mediana_ref = desv.rolling(window=ventana, min_periods=ventana).median()
    vol_ok = desv >= (min_vol_rel * desv_mediana_ref)

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_ref"] = desv_mediana_ref
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, min_vol_rel):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, min_vol_rel)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy(dtype=bool)
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if vol_ok_vals[i] and zi < -umbral_z:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo_arr[i] = True
            elif vol_ok_vals[i] and zi > umbral_z:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto