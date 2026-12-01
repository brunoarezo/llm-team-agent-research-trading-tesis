import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "disp_min": (0.5, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_min, hold_max):
    # df_a = gbpusd, df_b = eurgbp
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Suma de log-precios: aprox. log(eurusd) implícito, ya que
    # gbpusd * eurgbp = eurusd (relación triangular)
    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv

    # dispersión de referencia: media del valor absoluto de la variación
    # barra a barra del residuo, para exigir amplitud real (no ruido)
    diff_abs = s.diff().abs()
    disp_ref = diff_abs.rolling(window=ventana, min_periods=ventana).mean()

    disp_ok = desv > (disp_min * disp_ref)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["s"] = s
    out["media_s"] = media
    out["desv_s"] = desv
    out["z"] = z
    out["disp_ref"] = disp_ref
    out["disp_ok"] = disp_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_min, hold_max)

    # Todo se evalúa con la barra cerrada anterior (sin usar el z de la barra actual)
    z_prev = ind["z"].shift(1)
    disp_ok_prev = ind["disp_ok"].shift(1)

    z_valid = z_prev.notna() & disp_ok_prev.notna()

    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    cond_entrada_largo = z_valid & (z_prev < -umbral_z_entrada) & disp_ok_prev
    cond_entrada_corto = z_valid & (z_prev > umbral_z_entrada) & disp_ok_prev
    cond_salida_z = z_valid & (z_prev.abs() < umbral_z_salida)

    entradas_largo[cond_entrada_largo] = True
    entradas_corto[cond_entrada_corto & ~cond_entrada_largo] = True

    # Simulación secuencial de estado para aplicar la salida por z o por hold_max,
    # sin usar información futura (todo basado en z_prev, ya calculado con
    # datos hasta la barra anterior).
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    idx = df_a.index
    n = len(idx)

    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)

    ent_largo_arr = entradas_largo.to_numpy()
    ent_corto_arr = entradas_corto.to_numpy()
    sal_z_arr = cond_salida_z.to_numpy()

    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            if sal_z_arr[i] or barras_en_posicion >= hold_max:
                sal_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if sal_z_arr[i] or barras_en_posicion >= hold_max:
                sal_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if ent_largo_arr[i]:
                ent_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif ent_corto_arr[i]:
                ent_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(ent_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto