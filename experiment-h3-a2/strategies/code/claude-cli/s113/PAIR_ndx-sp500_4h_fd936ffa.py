import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_beta": (40, 150, "int"),
    "ventana_z": (30, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _beta_movil(df_a, df_b, ventana_beta):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(ventana_beta, min_periods=ventana_beta).std()
    vol_b = ret_b.rolling(ventana_beta, min_periods=ventana_beta).std()
    beta = (vol_a / vol_b).shift(1)
    return log_a, log_b, beta


def indicators(df_a, df_b, ventana_beta, ventana_z, entry_z, exit_z, hold_max):
    log_a, log_b, beta = _beta_movil(df_a, df_b, ventana_beta)

    spread = log_a - beta * log_b
    media = spread.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(ventana_z, min_periods=ventana_z).std()
    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_beta, ventana_z, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana_beta, ventana_z, entry_z, exit_z, hold_max)
    z = ind["z"]
    n = len(df_a)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto