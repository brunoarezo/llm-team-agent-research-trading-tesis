import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "min_rango": (0.0001, 0.01, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_rango, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Suma de log-precios: el dólar entra invertido en cada pata, por lo que
    # se cancela parcialmente y el residuo aproxima el cruce eur-chf.
    s = log_a + log_b

    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (s - media) / desv.replace(0.0, np.nan)

    # Amplitud reciente del residuo (rango verdadero simplificado sobre s),
    # usando solo barras pasadas y presentes.
    ventana_rango = max(int(ventana / 4), 2)
    rango_medio = (
        s.rolling(ventana_rango, min_periods=ventana_rango).max()
        - s.rolling(ventana_rango, min_periods=ventana_rango).min()
    )

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media_s"] = media
    out["desv_s"] = desv
    out["z"] = z
    out["rango_medio"] = rango_medio
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_rango, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_rango, hold_max)
    z = ind["z"]
    rango_medio = ind["rango_medio"]

    valido = z.notna() & rango_medio.notna() & (rango_medio > min_rango)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    valido_vals = valido.values
    n = len(df_a.index)

    for i in range(n):
        zi = z_vals[i]
        es_valido = valido_vals[i]

        if posicion == 0:
            if es_valido:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = False
            if not math.isnan(zi):
                if posicion == 1 and zi >= -umbral_salida:
                    salir_por_reversion = True
                elif posicion == -1 and zi <= umbral_salida:
                    salir_por_reversion = True

            salir_por_tiempo = barras_en_posicion >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto