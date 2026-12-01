import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "barras_max": (20, 120, "int"),
}

_VENTANA_VOLUMEN = 50  # ventana fija para el filtro de actividad (mediana de tics)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, barras_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    z_prev = z.shift(1)

    vol_mediana_a = df_a["volume"].rolling(window=_VENTANA_VOLUMEN, min_periods=_VENTANA_VOLUMEN).median()
    vol_mediana_b = df_b["volume"].rolling(window=_VENTANA_VOLUMEN, min_periods=_VENTANA_VOLUMEN).median()
    filtro_actividad = (df_a["volume"] > vol_mediana_a) & (df_b["volume"] > vol_mediana_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    out["vol_mediana_a"] = vol_mediana_a
    out["vol_mediana_b"] = vol_mediana_b
    out["filtro_actividad"] = filtro_actividad

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, barras_max)

    z = ind["z"]
    z_prev = ind["z_prev"]
    filtro = ind["filtro_actividad"]

    cond_entrada_largo = (z < -umbral_entrada) & (z_prev >= z) & filtro
    cond_entrada_corto = (z > umbral_entrada) & (z_prev <= z) & filtro

    cond_entrada_largo = cond_entrada_largo.fillna(False)
    cond_entrada_corto = cond_entrada_corto.fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    entl_vals = cond_entrada_largo.to_numpy()
    entc_vals = cond_entrada_corto.to_numpy()

    for i in range(n):
        zt = z_vals[i]

        if estado == 0:
            if math.isnan(zt):
                continue
            if entl_vals[i]:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif entc_vals[i]:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            reversion_completa = (not math.isnan(zt)) and abs(zt) < umbral_salida
            ruptura_regimen = (not math.isnan(zt)) and abs(zt) > umbral_stop
            tiempo_agotado = barras_en_pos >= barras_max
            if reversion_completa or ruptura_regimen or tiempo_agotado:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            reversion_completa = (not math.isnan(zt)) and abs(zt) < umbral_salida
            ruptura_regimen = (not math.isnan(zt)) and abs(zt) > umbral_stop
            tiempo_agotado = barras_en_pos >= barras_max
            if reversion_completa or ruptura_regimen or tiempo_agotado:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto