import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_ruptura": (2.5, 5.0, "float"),
    "max_barras": (12, 96, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    horas = spread.index.hour
    horario_activo = pd.Series((horas >= 7) & (horas < 21), index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["horario_activo"] = horario_activo
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, max_barras)
    z = ind["z"]
    horario_activo = ind["horario_activo"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    activo_vals = horario_activo.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        activo_i = bool(activo_vals[i])

        if np.isnan(zi):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if activo_i:
                if zi < -umbral_entrada:
                    entradas_largo.iat[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_entrada:
                    entradas_corto.iat[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False
            if abs(zi) < umbral_salida:
                salir = True
            elif abs(zi) > umbral_ruptura:
                salir = True
            elif barras_en_posicion >= max_barras:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto