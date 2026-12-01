import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (50, 350, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (10, 100, "int"),
    "ventana_volumen": (20, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, ventana_volumen):
    # df_a = eurjpy, df_b = gbpjpy. El spread es el EURGBP implícito en log.
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    # Actividad combinada de ambas patas del par en la barra de señal.
    vol_combinado = (df_a["volume"] + df_b["volume"]) / 2.0
    vol_mediana = vol_combinado.rolling(window=ventana_volumen, min_periods=ventana_volumen).median()
    filtro_volumen = vol_combinado > vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_combinado"] = vol_combinado
    out["vol_mediana"] = vol_mediana
    out["filtro_volumen"] = filtro_volumen
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, ventana_volumen):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, ventana_volumen)
    z = ind["z"]
    filtro_volumen = ind["filtro_volumen"]

    n = len(z)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    vol_ok = filtro_volumen.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread (compra eurjpy/vende gbpjpy), -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if estado == 0:
            if vol_ok[i] and zi < -umbral_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_posicion = 0
            elif vol_ok[i] and zi > umbral_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_posicion = 0

        elif estado == 1:
            barras_en_posicion += 1
            cruce_media = zi >= 0.0
            reversion_parcial = abs(zi) < umbral_salida
            tiempo_agotado = barras_en_posicion >= max_barras
            corte_estructural = abs(zi) > 4.0
            if cruce_media or reversion_parcial or tiempo_agotado or corte_estructural:
                salidas_largo[i] = True
                estado = 0
                barras_en_posicion = 0

        elif estado == -1:
            barras_en_posicion += 1
            cruce_media = zi <= 0.0
            reversion_parcial = abs(zi) < umbral_salida
            tiempo_agotado = barras_en_posicion >= max_barras
            corte_estructural = abs(zi) > 4.0
            if cruce_media or reversion_parcial or tiempo_agotado or corte_estructural:
                salidas_corto[i] = True
                estado = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto