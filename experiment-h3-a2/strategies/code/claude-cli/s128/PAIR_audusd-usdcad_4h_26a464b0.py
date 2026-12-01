import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "confirmacion_barras": (1, 5, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, confirmacion_barras, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # audusd está expuesto al dólar en el denominador (aud/usd), usdcad en el
    # numerador (usd/cad): ambos suben con aud fuerte o cad débil, así que la
    # suma de logs cancela parcialmente el factor dólar y deja el eje aud/cad.
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desviacion.replace(0.0, np.nan)

    z_bajo_umbral_entrada = z < -umbral_entrada
    z_sobre_umbral_entrada = z > umbral_entrada

    confirmado_bajo = z_bajo_umbral_entrada.rolling(window=confirmacion_barras, min_periods=confirmacion_barras).sum() >= confirmacion_barras
    confirmado_sobre = z_sobre_umbral_entrada.rolling(window=confirmacion_barras, min_periods=confirmacion_barras).sum() >= confirmacion_barras

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["confirmado_bajo"] = confirmado_bajo
    out["confirmado_sobre"] = confirmado_sobre
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, confirmacion_barras, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, confirmacion_barras, hold_max)
    z = ind["z"]
    confirmado_bajo = ind["confirmado_bajo"].fillna(False)
    confirmado_sobre = ind["confirmado_sobre"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    conf_bajo = confirmado_bajo.to_numpy()
    conf_sobre = confirmado_sobre.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and conf_bajo[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido and conf_sobre[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (valido and zi >= -umbral_salida) or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (valido and zi <= umbral_salida) or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto