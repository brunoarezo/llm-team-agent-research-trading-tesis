import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "vol_max": (1.0, 4.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desviacion

    mediana_desv = desviacion.rolling(window=250, min_periods=ventana).median()
    regimen_valido = desviacion < (vol_max * mediana_desv)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["regimen_valido"] = regimen_valido
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_max, hold_max)
    z = ind["z"]
    regimen_valido = ind["regimen_valido"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    regimen_vals = regimen_valido.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = regimen_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if valido and zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido and zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(zi) < umbral_z_salida or barras_en_posicion >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(zi) < umbral_z_salida or barras_en_posicion >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto