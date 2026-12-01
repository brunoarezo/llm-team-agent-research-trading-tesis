import numpy as np
import pandas as pd

# Estrategia de reversión del spread usdcad/usdchf (dólar de mercancías vs
# dólar refugio, tras cancelar el dólar común a ambos pares).
#
#   df_a -> usdcad
#   df_b -> usdchf
#
# spread = log(usdcad.close) - log(usdchf.close)
# z = (spread - media_movil(spread, ventana)) / desviacion(spread, ventana)
#
# "Largo" el spread = largo usdcad / corto usdchf (se compra el spread cuando
# está barato, tras un cruce de z hacia abajo del umbral negativo).
# "Corto" el spread = corto usdcad / largo usdchf (cuando el spread está
# caro, cruce de z hacia arriba del umbral positivo).
#
# El filtro de volatilidad (vol_ok) exige que la desviación típica móvil de
# la ventana esté por encima de su propia mediana histórica reciente
# (mediana móvil causal sobre "ventana_vol" barras), para no operar
# dislocaciones demasiado pequeñas frente al doble spread de las dos patas.

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_vol": (50, 400, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = (log_a - log_b).reindex(df_a.index)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z_score = (spread - media) / desviacion

    # Mediana histórica causal de la propia desviación típica móvil (solo
    # pasado + barra actual, ninguna barra futura).
    desv_mediana = desviacion.rolling(window=ventana_vol, min_periods=ventana_vol).median()
    vol_ok = desviacion > desv_mediana

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z_score": z_score,
            "desv_mediana": desv_mediana,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, hold_max)

    z = ind["z_score"].to_numpy()
    vol_ok = ind["vol_ok"].fillna(False).to_numpy()
    idx = ind.index
    n = len(idx)

    entra_largo = np.zeros(n, dtype=bool)
    sale_largo = np.zeros(n, dtype=bool)
    entra_corto = np.zeros(n, dtype=bool)
    sale_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    z_prev = np.nan

    for i in range(n):
        z_i = z[i]

        if np.isnan(z_i) or np.isnan(z_prev):
            z_prev = z_i
            continue

        if position == 0:
            cruce_abajo = (z_prev >= -umbral_entrada) and (z_i < -umbral_entrada)
            cruce_arriba = (z_prev <= umbral_entrada) and (z_i > umbral_entrada)

            if cruce_abajo and vol_ok[i]:
                entra_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif cruce_arriba and vol_ok[i]:
                entra_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salida_por_reversion = abs(z_i) < umbral_salida
            salida_por_tiempo = bars_in_pos >= hold_max

            if position == 1 and (salida_por_reversion or salida_por_tiempo):
                sale_largo[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (salida_por_reversion or salida_por_tiempo):
                sale_corto[i] = True
                position = 0
                bars_in_pos = 0

        z_prev = z_i

    entradas_largo = pd.Series(entra_largo, index=idx)
    salidas_largo = pd.Series(sale_largo, index=idx)
    entradas_corto = pd.Series(entra_corto, index=idx)
    salidas_corto = pd.Series(sale_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto