import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "n_z": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(1.0 / df_b["close"])

    base_a = log_a.rolling(ventana, min_periods=ventana).apply(
        lambda x: x[0], raw=True
    )
    base_b = log_b.rolling(ventana, min_periods=ventana).apply(
        lambda x: x[0], raw=True
    )

    norm_a = log_a - base_a
    norm_b = log_b - base_b

    spread = (norm_a - norm_b).reindex(df_a.index)
    return spread


def indicators(df_a, df_b, ventana, n_z, z_entrada, z_salida, hold_max):
    spread = _spread(df_a, df_b, ventana)

    media = spread.rolling(n_z, min_periods=n_z).mean()
    desv = spread.rolling(n_z, min_periods=n_z).std(ddof=0)
    desv_segura = desv.replace(0.0, np.nan)

    z = (spread - media) / desv_segura

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, n_z, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, n_z, z_entrada, z_salida, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto