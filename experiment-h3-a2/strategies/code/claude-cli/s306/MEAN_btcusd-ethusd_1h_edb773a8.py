import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "umbral_z_stop": (3.0, 6.0, "float"),
    "hold_max": (24, 400, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(ventana, min_periods=ventana).mean()
    desv = ratio.rolling(ventana, min_periods=ventana).std()
    z = (ratio - media) / desv

    mediana_desv = desv.rolling(500, min_periods=ventana).median()
    dislocacion_real = desv > mediana_desv

    df = pd.DataFrame(index=df_a.index)
    df["ratio"] = ratio
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["mediana_desv"] = mediana_desv
    df["dislocacion_real"] = dislocacion_real
    return df


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max)
    z = ind["z"]
    dislocacion_real = ind["dislocacion_real"]
    valido = z.notna() & dislocacion_real.fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    valido_vals = valido.values

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valido_vals[i]

        if posicion == 0:
            if not np.isnan(zi) and vi:
                if zi < -umbral_z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi):
                if abs(zi) < umbral_z_salida:
                    salir = True
                elif abs(zi) > umbral_z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto