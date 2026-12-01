import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "min_amp": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, min_amp, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    mean_a = log_a.rolling(ventana).mean()
    std_a = log_a.rolling(ventana).std()
    mean_b = log_b.rolling(ventana).mean()
    std_b = log_b.rolling(ventana).std()

    norm_a = (log_a - mean_a) / std_a
    norm_b = (log_b - mean_b) / std_b

    residuo = norm_a - norm_b
    media_res = residuo.rolling(ventana).mean()
    desv_res = residuo.rolling(ventana).std()

    z_score = (residuo - media_res) / desv_res

    amplitud = residuo.abs()
    escala_amp = desv_res.rolling(ventana).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["residuo"] = residuo
    out["media_res"] = media_res
    out["desv_res"] = desv_res
    out["z_score"] = z_score
    out["amplitud"] = amplitud
    out["escala_amp"] = escala_amp

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, min_amp, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, min_amp, hold_max)

    z = ind["z_score"]
    amp = ind["amplitud"]
    escala = ind["escala_amp"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    amp_vals = amp.to_numpy()
    escala_vals = escala.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for i in range(n):
        zi = z_vals[i]
        ai = amp_vals[i]
        ei = escala_vals[i]

        if np.isnan(zi) or np.isnan(ai) or np.isnan(ei):
            continue

        amp_ok = ai > (min_amp * ei)

        if estado == 0:
            if zi < -z_entrada and amp_ok:
                entradas_largo[i] = True
                estado = 1
                barra_entrada = i
            elif zi > z_entrada and amp_ok:
                entradas_corto[i] = True
                estado = -1
                barra_entrada = i

        elif estado == 1:
            barras_en_pos = i - barra_entrada
            if zi >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barra_entrada = -1

        elif estado == -1:
            barras_en_pos = i - barra_entrada
            if zi <= z_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barra_entrada = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto