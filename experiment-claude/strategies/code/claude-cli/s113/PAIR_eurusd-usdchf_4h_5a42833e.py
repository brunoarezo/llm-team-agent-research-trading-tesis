import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancla_n": (60, 400, "int"),
    "disp_n": (10, 80, "int"),
    "k_entrada": (1.5, 3.5, "float"),
    "k_salida": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def _residuo(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    residuo = log_a + log_b
    return residuo.reindex(df_a.index)


def indicators(df_a, df_b, ancla_n, disp_n, k_entrada, k_salida, hold_max):
    residuo = _residuo(df_a, df_b)

    media = residuo.rolling(window=ancla_n, min_periods=ancla_n).mean()
    disp = residuo.rolling(window=disp_n, min_periods=disp_n).std(ddof=0)

    z = (residuo - media) / disp
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media"] = media
    out["disp"] = disp
    out["z"] = z
    out["umbral_entrada_inf"] = -k_entrada
    out["umbral_entrada_sup"] = k_entrada
    out["umbral_salida_inf"] = -k_salida
    out["umbral_salida_sup"] = k_salida
    return out


def generate_signals(df_a, df_b, ancla_n, disp_n, k_entrada, k_salida, hold_max):
    ind = indicators(df_a, df_b, ancla_n, disp_n, k_entrada, k_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    en_largo = np.zeros(n, dtype=bool)
    en_corto = np.zeros(n, dtype=bool)
    salir_largo = np.zeros(n, dtype=bool)
    salir_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]
        zp = z_prev_vals[i]

        valido = not (math.isnan(zv) or math.isnan(zp))

        if posicion == 0:
            if valido:
                cruce_bajo_entrada = (zp >= -k_entrada) and (zv < -k_entrada)
                cruce_alto_entrada = (zp <= k_entrada) and (zv > k_entrada)

                if cruce_bajo_entrada and not cruce_alto_entrada:
                    en_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif cruce_alto_entrada and not cruce_bajo_entrada:
                    en_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            cruce_salida = valido and (zp <= -k_salida) and (zv > -k_salida)
            agotado = barras_en_pos >= hold_max
            if cruce_salida or agotado:
                salir_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruce_salida = valido and (zp >= k_salida) and (zv < k_salida)
            agotado = barras_en_pos >= hold_max
            if cruce_salida or agotado:
                salir_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = en_largo
    salidas_largo[:] = salir_largo
    entradas_corto[:] = en_corto
    salidas_corto[:] = salir_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto