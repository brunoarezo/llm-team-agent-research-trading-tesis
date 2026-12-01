import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    es_primera_barra_sesion = pd.Series(False, index=spread.index)
    fechas = pd.Series(spread.index, index=spread.index).apply(
        lambda ts: ts.date() if hasattr(ts, "date") else ts
    )
    es_primera_barra_sesion = fechas != fechas.shift(1)
    es_primera_barra_sesion.iloc[0] = True

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)
    out["primera_barra_sesion"] = es_primera_barra_sesion

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)

    z = ind["z"]
    z_prev = ind["z_prev"]
    primera_barra = ind["primera_barra_sesion"]

    valido = z.notna() & z_prev.notna() & (~primera_barra)

    cruce_barato = valido & (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_caro = valido & (z > umbral_entrada) & (z_prev <= umbral_entrada)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    cruce_barato_vals = cruce_barato.values
    cruce_caro_vals = cruce_caro.values

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if cruce_barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruce_caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = (not np.isnan(zi)) and (abs(zi) < umbral_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto