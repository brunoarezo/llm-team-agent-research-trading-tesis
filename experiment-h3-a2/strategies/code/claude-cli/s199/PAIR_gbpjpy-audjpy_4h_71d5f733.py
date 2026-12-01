import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_beta": (20, 200, "int"),
    "ventana_z": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_beta, ventana_z, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov_ab = log_a.rolling(ventana_beta).cov(log_b)
    var_b = log_b.rolling(ventana_beta).var()
    beta = cov_ab / var_b

    residuo = log_a - beta * log_b

    media_z = residuo.rolling(ventana_z).mean()
    desv_z = residuo.rolling(ventana_z).std()
    z = (residuo - media_z) / desv_z

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["residuo"] = residuo
    out["media_z"] = media_z
    out["desv_z"] = desv_z
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_beta, ventana_z, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_beta, ventana_z, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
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