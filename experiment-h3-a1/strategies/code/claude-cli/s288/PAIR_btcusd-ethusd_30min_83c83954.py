import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_in": (1.0, 3.0, "float"),
    "umbral_z_out": (0.1, 1.5, "float"),
    "umbral_z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_in, umbral_z_out, umbral_z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_b - log_a

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame({
        "log_a": log_a,
        "log_b": log_b,
        "spread": spread,
        "media": media,
        "desv": desv,
        "z": z,
    }, index=df_a.index)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_in, umbral_z_out, umbral_z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_in, umbral_z_out, umbral_z_stop, hold_max)
    z = ind["z"]

    n = len(z)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -umbral_z_in:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > umbral_z_in:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if (zi > -umbral_z_out) or (zi < -umbral_z_stop) or (barras_en_pos >= hold_max):
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if (zi < umbral_z_out) or (zi > umbral_z_stop) or (barras_en_pos >= hold_max):
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto