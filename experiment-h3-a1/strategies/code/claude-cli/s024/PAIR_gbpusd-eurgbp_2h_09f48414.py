import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "max_barras": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    # Historia de la propia desviación típica para filtrar rupturas de la relación.
    # Se usa una ventana amplia (M = 5x la ventana base) mirando solo hacia atrás.
    m_hist = max(ventana * 5, ventana + 1)
    percentil_desv = desv.rolling(window=m_hist, min_periods=ventana).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["percentil_desv"] = percentil_desv

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras)
    z = ind["z"]
    percentil_desv = ind["percentil_desv"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Filtro: no entrar si la volatilidad del spread está en el decil superior
    # de su propia historia reciente (posible ruptura estructural de la relación).
    filtro_vol_ok = percentil_desv < 0.9

    z_vals = z.to_numpy()
    filtro_vals = filtro_vol_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        filtro_i = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if filtro_i and zi < -umbral_entrada:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif filtro_i and zi > umbral_entrada:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if zi > -umbral_salida or zi < -umbral_stop or barras_en_pos >= max_barras:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi < umbral_salida or zi > umbral_stop or barras_en_pos >= max_barras:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto