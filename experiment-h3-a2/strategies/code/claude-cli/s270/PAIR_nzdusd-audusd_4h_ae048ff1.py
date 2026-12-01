import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "act_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, act_mult, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    desviacion_segura = desviacion.replace(0.0, np.nan)
    z_score = (spread - media) / desviacion_segura

    vol_ma_a = df_a["volume"].rolling(window=50, min_periods=50).mean()
    vol_ma_b = df_b["volume"].rolling(window=50, min_periods=50).mean()
    actividad_a = df_a["volume"] / vol_ma_a.replace(0.0, np.nan)
    actividad_b = df_b["volume"] / vol_ma_b.replace(0.0, np.nan)
    actividad = pd.concat([actividad_a, actividad_b], axis=1).max(axis=1)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z_score": z_score,
            "actividad": actividad,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, act_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, act_mult, hold_max)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z_score"].to_numpy(copy=True)
    act_vals = ind["actividad"].to_numpy(copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ai = act_vals[i]
        if np.isnan(zi) or np.isnan(ai):
            continue

        if posicion == 0:
            if zi < -entry_z and ai >= act_mult:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > entry_z and ai >= act_mult:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )