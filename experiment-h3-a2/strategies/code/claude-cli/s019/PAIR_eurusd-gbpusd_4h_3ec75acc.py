import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, k_entrada, k_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Log-ratio eurusd/gbpusd == log(eurusd) - log(gbpusd), residuo ~ log(eurgbp)
    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["banda_entrada_sup"] = media + k_entrada * desv
    out["banda_entrada_inf"] = media - k_entrada * desv
    out["banda_salida_sup"] = media + k_salida * desv
    out["banda_salida_inf"] = media - k_salida * desv
    return out


def generate_signals(df_a, df_b, ventana, k_entrada, k_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, k_entrada, k_salida, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(z)
    z_vals = z.values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Estado: 0 = plano, 1 = largo el spread (largo A / corto B), -1 = corto el spread
    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            zi_prev = z_vals[i - 1] if i > 0 else np.nan
            if np.isnan(zi_prev):
                continue

            # Entrada solo en el cruce hacia fuera de la banda de entrada,
            # así se permite reentrada cada vez que se reatraviesa la banda.
            cruce_abajo = (zi_prev >= -k_entrada) and (zi < -k_entrada)
            cruce_arriba = (zi_prev <= k_entrada) and (zi > k_entrada)

            if cruce_abajo:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruce_arriba:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -k_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= k_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto