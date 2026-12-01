import pandas as pd
import numpy as np


PARAM_SPACE = {
    "ventana_z": (30, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ventana_tendencia": (5, 40, "int"),
    "umbral_pendiente": (0.1, 2.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, ventana_tendencia, umbral_pendiente, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(ventana_z).mean()
    std = log_ratio.rolling(ventana_z).std()
    std_safe = std.replace(0.0, np.nan)
    z_score = (log_ratio - media) / std_safe

    # Pendiente de la media del log-cociente sobre 'ventana_tendencia' barras,
    # normalizada por la desviacion (adimensional, comparable entre regimenes).
    pendiente = media.diff(ventana_tendencia)
    pendiente_norm = pendiente / std_safe

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "std": std,
            "z_score": z_score,
            "pendiente": pendiente,
            "pendiente_norm": pendiente_norm,
        }
    )
    return out.reindex(df_a.index)


def generate_signals(df_a, df_b, ventana_z, umbral_z, ventana_tendencia, umbral_pendiente, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, ventana_tendencia, umbral_pendiente, hold_max)
    idx = df_a.index

    z = ind["z_score"]
    pendiente_norm = ind["pendiente_norm"]

    sin_deriva = pendiente_norm.abs() <= umbral_pendiente
    cond_largo = (z < -umbral_z) & sin_deriva
    cond_corto = (z > umbral_z) & sin_deriva

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    cond_largo_vals = cond_largo.to_numpy()
    cond_corto_vals = cond_corto.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if cond_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if zi >= 0.0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0.0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto