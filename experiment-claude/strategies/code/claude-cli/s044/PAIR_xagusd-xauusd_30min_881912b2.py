import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_retorno": (3, 40, "int"),
    "m_ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, n_retorno, m_ventana, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retorno logarítmico acumulado de n barras de cada pata (usa solo datos pasados)
    ret_a = log_a - log_a.shift(n_retorno)
    ret_b = log_b - log_b.shift(n_retorno)

    # Diferencial de retornos: xagusd (B) menos xauusd (A) según enunciado
    # aquí df_a = xauusd, df_b = xagusd -> diff = ret_b - ret_a
    diff = ret_b - ret_a

    media = diff.rolling(m_ventana).mean()
    desviacion = diff.rolling(m_ventana).std(ddof=0)

    z = (diff - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=close_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["umbral_z"] = umbral_z
    return out


def generate_signals(df_a, df_b, n_retorno, m_ventana, umbral_z, hold_max):
    ind = indicators(df_a, df_b, n_retorno, m_ventana, umbral_z, hold_max)
    diff = ind["diff"]
    z = ind["z"]

    idx = diff.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    diff_vals = diff.to_numpy()
    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    signo_prev = 0.0  # signo del diff en la barra anterior, para detectar cruce de cero

    for i in range(n):
        d = diff_vals[i]
        zz = z_vals[i]

        if math.isnan(d) or math.isnan(zz):
            signo_prev = 0.0 if math.isnan(d) else np.sign(d)
            continue

        signo_actual = np.sign(d)

        if posicion == 0:
            if zz <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zz >= umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_cero = (signo_prev != 0.0) and (signo_actual != 0.0) and (signo_actual != signo_prev)
            vuelta_a_cero = (signo_actual == 0.0)
            forzar_salida = barras_en_pos >= hold_max

            if posicion == 1:
                if vuelta_a_cero or cruce_cero or forzar_salida:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if vuelta_a_cero or cruce_cero or forzar_salida:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

        signo_prev = signo_actual

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto