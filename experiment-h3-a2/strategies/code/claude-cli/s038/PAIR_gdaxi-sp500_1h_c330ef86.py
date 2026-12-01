import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 250, "int"),
    "umbral_entrada": (0.8, 2.5, "float"),
    "umbral_salida": (2.5, 5.0, "float"),
    "min_vol": (0.0005, 0.01, "float"),
    "barras_max": (20, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_vol, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_acum_a = log_a - log_a.shift(ventana)
    ret_acum_b = log_b - log_b.shift(ventana)

    spread = ret_acum_a - ret_acum_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_vol, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_vol, barras_max)
    z = ind["z"]
    desviacion = ind["desviacion"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    desv_vals = desviacion.to_numpy()

    vol_ok = desv_vals > min_vol
    valid = ~np.isnan(z_vals) & vol_ok

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valid[i]

        if posicion == 0:
            if vi and zi < -umbral_entrada:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_entrada:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                salir = False
                if not np.isnan(zi) and zi >= 0.0:
                    salir = True
                elif not np.isnan(zi) and zi < -umbral_salida:
                    salir = True
                elif barras_en_posicion >= barras_max:
                    salir = True
                if salir:
                    salidas_largo.iat[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                salir = False
                if not np.isnan(zi) and zi <= 0.0:
                    salir = True
                elif not np.isnan(zi) and zi > umbral_salida:
                    salir = True
                elif barras_en_posicion >= barras_max:
                    salir = True
                if salir:
                    salidas_corto.iat[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto