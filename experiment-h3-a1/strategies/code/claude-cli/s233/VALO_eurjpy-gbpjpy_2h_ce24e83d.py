import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    d = log_a - log_b
    media = d.rolling(window=ventana, min_periods=ventana).mean()
    desv = d.rolling(window=ventana, min_periods=ventana).std()
    z = (d - media) / desv

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    mediana_vol_a = vol_a.rolling(window=ventana, min_periods=ventana).median()
    mediana_vol_b = vol_b.rolling(window=ventana, min_periods=ventana).median()
    actividad = (vol_a > mediana_vol_a) & (vol_b > mediana_vol_b)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = d
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["mediana_vol_a"] = mediana_vol_a
    out["mediana_vol_b"] = mediana_vol_b
    out["actividad"] = actividad

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    actividad = ind["actividad"].fillna(False)

    n = len(df_a)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    act_vals = actividad.to_numpy()

    posicion = 0  # 0: plana, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        acti = act_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if acti and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif acti and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto