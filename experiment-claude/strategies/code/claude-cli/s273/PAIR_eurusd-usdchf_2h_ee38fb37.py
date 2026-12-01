import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Residuo = log(eurusd) + log(usdchf) = log(eurchf) sintetico
    residuo = log_a + log_b

    media = residuo.rolling(window=ventana, min_periods=ventana).mean()
    desv = residuo.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (residuo - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zt = z_vals[i]

        if np.isnan(zt):
            # sin datos suficientes: no se puede decidir, permanece como esta
            if estado == 1:
                barras_en_pos += 1
            elif estado == -1:
                barras_en_pos += 1
            continue

        if estado == 0:
            # Buscar entrada: spread barato (residuo/eurchf hundido) -> largo
            if zt < -umbral_entrada:
                entradas_largo.iat[i] = True
                estado = 1
                barras_en_pos = 0
            elif zt > umbral_entrada:
                entradas_corto.iat[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            salir = (zt > -umbral_salida) or (zt < -umbral_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iat[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            salir = (zt < umbral_salida) or (zt > umbral_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iat[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto